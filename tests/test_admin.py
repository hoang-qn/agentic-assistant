"""Owner-only demo controls must affect the shared quota counters."""

import time

from fastapi.testclient import TestClient

from app import auth
from app.config import Settings
from app.main import create_app


class FakeRagIndex:
    def index_document(self, _document):
        return [object()]


class RoleClient:
    """Keep separate role cookies while sharing one app lifespan and event loop."""

    def __init__(self, client: TestClient):
        self.client = client
        self.cookies: dict[str, str] = {}

    def request(self, method: str, path: str, **kwargs):
        self.client.cookies.clear()
        self.client.cookies.update(self.cookies)
        response = self.client.request(method, path, **kwargs)
        self.cookies = dict(self.client.cookies.items())
        return response

    def get(self, path: str, **kwargs):
        return self.request("GET", path, **kwargs)

    def post(self, path: str, **kwargs):
        return self.request("POST", path, **kwargs)

    def patch(self, path: str, **kwargs):
        return self.request("PATCH", path, **kwargs)

    def put(self, path: str, **kwargs):
        return self.request("PUT", path, **kwargs)


def test_admin_access_and_quota_changes(monkeypatch, tmp_path):
    async def verify(_self, token):
        uid = "owner" if token.startswith("owner") else "member"
        return {
            "sub": uid,
            "email": f"{uid}@example.com",
            "email_verified": True,
            "auth_time": int(time.time()),
        }

    monkeypatch.setattr(auth.FirebaseTokenVerifier, "verify", verify)
    settings = Settings(
        _env_file=None,
        demo_mode=True,
        demo_cookie_secure=False,
        gemini_api_key="test-key",
        firebase_project_id="project",
        firebase_web_api_key="public-key",
        owner_firebase_uid="owner",
        database_path=str(tmp_path / "demo.db"),
        upload_dir=str(tmp_path / "uploads"),
        rag_store_dir=str(tmp_path / "chroma"),
        auth_daily_conversations_per_user=1,
    )
    app = create_app(settings, rag_index=FakeRagIndex())
    with TestClient(app) as client:
        guest, owner, member = (RoleClient(client) for _ in range(3))
        assert guest.get("/admin").status_code == 403
        assert guest.get("/api/admin/overview").status_code == 403
        for role_client, token in ((owner, "owner"), (member, "member")):
            result = role_client.post("/api/auth/session", json={"id_token": token * 30})
            assert result.status_code == 200
        assert member.get("/admin").status_code == 403
        assert member.get("/api/admin/overview").status_code == 403
        assert owner.get("/admin").status_code == 200
        assert owner.get("/api/admin/overview").status_code == 200
        csrf = {"X-Agentic-CSRF": owner.cookies["agentic_csrf"]}
        quotas = owner.get("/api/admin/overview").json()["settings"]
        quotas["guest_daily_chats"] = 2
        assert owner.patch("/api/admin/settings", json=quotas).status_code == 403
        assert owner.patch("/api/admin/settings", json=quotas, headers=csrf).status_code == 200
        assert guest.get("/api/config").json()["demo_daily_chats_per_visitor"] == 2
        first_conversation = member.post("/api/conversations", json={}, headers={
            "X-Agentic-CSRF": member.cookies["agentic_csrf"]
        })
        assert first_conversation.status_code == 201
        assert member.post(
            "/api/chat/stream",
            json={"message": "Wrong retry", "provider": "gemini",
                  "conversation_id": first_conversation.json()["id"], "retry_last": True},
            headers={"X-Agentic-CSRF": member.cookies["agentic_csrf"]},
        ).status_code == 409
        assert member.post("/api/conversations", json={}, headers={
            "X-Agentic-CSRF": member.cookies["agentic_csrf"]
        }).status_code == 429
        assert member.post(
            "/api/chat/stream", json={"message": "Hello", "provider": "gemini"},
            headers={"X-Agentic-CSRF": member.cookies["agentic_csrf"]},
        ).status_code == 429
        before_override = owner.get("/api/admin/overview").json()
        assert before_override["usage"]["chats_total"] == 0
        assert owner.put(
            "/api/admin/users/member/quota",
            json={"daily_chats": 3, "daily_conversations": 2},
            headers=csrf,
        ).status_code == 200
        assert member.post("/api/conversations", json={}, headers={
            "X-Agentic-CSRF": member.cookies["agentic_csrf"]
        }).status_code == 201
        assert owner.post(
            "/api/admin/usage/reset",
            json={"owner_id": "user:member", "reset_chats": False,
                  "reset_conversations": True},
            headers=csrf,
        ).status_code == 200
        overview = owner.get("/api/admin/overview").json()
        assert next(user for user in overview["users"] if user["uid"] == "member")[
            "conversations_used"
        ] == 0
        assert overview["usage"]["conversations_total"] == 0
        assert len(overview["audit"]) == 3
