"""Account sessions must stay separate from anonymous demo visitors."""

import time
from datetime import UTC, datetime, timedelta

import jwt
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from fastapi.testclient import TestClient

from app import auth
from app.config import Settings
from app.main import create_app


class FakeRagIndex:
    def index_document(self, _document):
        return [object()]


def test_firebase_session_isolated_from_guest_and_other_account(monkeypatch, tmp_path):
    async def verify(_self, token):
        return {"sub": token, "email": f"{token}@example.com", "email_verified": True,
                "auth_time": int(time.time())}

    monkeypatch.setattr(auth.FirebaseTokenVerifier, "verify", verify)
    settings = Settings(
        _env_file=None, demo_mode=True, demo_cookie_secure=False,
        gemini_api_key="test", firebase_project_id="project",
        firebase_web_api_key="public-web-key", owner_firebase_uid="owner",
        database_path=str(tmp_path / "demo.db"),
        upload_dir=str(tmp_path / "uploads"), rag_store_dir=str(tmp_path / "chroma"),
    )
    app = create_app(settings, rag_index=FakeRagIndex())
    with TestClient(app) as guest, TestClient(app) as first, TestClient(app) as second:
        guest_id = guest.post("/api/conversations", json={}).json()["id"]
        assert guest.get("/api/auth/me").json()["role"] == "guest"
        assert first.post("/api/auth/session", json={"id_token": "first" * 40}).status_code == 200
        assert second.post("/api/auth/session", json={"id_token": "second" * 40}).status_code == 200
        assert first.get("/api/auth/me").json()["role"] == "user"
        assert first.post("/api/conversations", json={}).status_code == 403
        csrf = first.cookies["agentic_csrf"]
        own = first.post("/api/conversations", json={},
                         headers={"X-Agentic-CSRF": csrf}).json()["id"]
        assert first.get("/api/conversations").json()[0]["id"] == own
        assert first.get(f"/api/conversations/{guest_id}/messages").status_code == 404
        assert second.get(f"/api/conversations/{own}/messages").status_code == 404
        assert guest.get(f"/api/conversations/{own}/messages").status_code == 404
        assert first.delete(
            "/api/auth/session", headers={"X-Agentic-CSRF": csrf}
        ).status_code == 204
        assert first.get("/api/auth/me").json()["role"] == "guest"


def test_auth_store_revokes_session(tmp_path):
    store = auth.AuthStore(str(tmp_path / "sessions.db"))
    store.initialize()
    token, csrf = store.create("uid", "a@example.com")
    assert store.get(token) == {"uid": "uid", "email": "a@example.com", "csrf": csrf}
    store.revoke(token)
    assert store.get(token) is None


@pytest.mark.asyncio
async def test_firebase_verifier_checks_signature_audience_and_issuer():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test")])
    certificate = (
        x509.CertificateBuilder().subject_name(name).issuer_name(name)
        .public_key(key.public_key()).serial_number(1)
        .not_valid_before(datetime.now(UTC) - timedelta(days=1))
        .not_valid_after(datetime.now(UTC) + timedelta(days=1))
        .sign(key, hashes.SHA256())
    )
    from cryptography.hazmat.primitives.serialization import Encoding

    verifier = auth.FirebaseTokenVerifier("correct-project")
    verifier._certificates = {"test-key": certificate.public_bytes(Encoding.PEM).decode()}
    verifier._refresh_at = time.monotonic() + 3600
    claims = {"sub": "user-1", "aud": "correct-project",
              "iss": "https://securetoken.google.com/correct-project",
              "iat": int(time.time()), "exp": int(time.time()) + 300,
              "auth_time": int(time.time()), "email_verified": True}
    token = jwt.encode(claims, key, algorithm="RS256", headers={"kid": "test-key"})
    assert (await verifier.verify(token))["sub"] == "user-1"
    bad_token = jwt.encode({**claims, "aud": "another-project"}, key,
                           algorithm="RS256", headers={"kid": "test-key"})
    with pytest.raises(ValueError):
        await verifier.verify(bad_token)
