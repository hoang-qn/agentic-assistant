"""Firebase identity verification and server-side browser sessions."""

from __future__ import annotations

import hashlib
import secrets
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx
import jwt
import psycopg
from cryptography import x509

SESSION_SECONDS = 5 * 24 * 60 * 60
CERT_URL = "https://www.googleapis.com/robot/v1/metadata/x509/securetoken@system.gserviceaccount.com"


class FirebaseTokenVerifier:
    def __init__(self, project_id: str):
        self.project_id = project_id
        self._certificates: dict[str, str] = {}
        self._refresh_at = 0.0

    async def verify(self, token: str) -> dict:
        if not token or len(token) > 8192:
            raise ValueError("Invalid identity token")
        try:
            header = jwt.get_unverified_header(token)
            if header.get("alg") != "RS256" or not isinstance(header.get("kid"), str):
                raise ValueError("Invalid identity token header")
            if time.monotonic() >= self._refresh_at or header["kid"] not in self._certificates:
                async with httpx.AsyncClient(timeout=10) as client:
                    response = await client.get(CERT_URL)
                    response.raise_for_status()
                certificates = response.json()
                if not isinstance(certificates, dict):
                    raise ValueError("Invalid certificate response")
                self._certificates = certificates
                self._refresh_at = time.monotonic() + 3600
            certificate = self._certificates.get(header["kid"])
            if not isinstance(certificate, str):
                raise ValueError("Unknown signing certificate")
            claims = jwt.decode(
                token,
                x509.load_pem_x509_certificate(certificate.encode()).public_key(),
                algorithms=["RS256"],
                audience=self.project_id,
                issuer=f"https://securetoken.google.com/{self.project_id}",
                options={"require": ["sub", "iat", "exp", "aud", "iss", "auth_time"]},
                leeway=30,
            )
            if not isinstance(claims.get("sub"), str) or not 1 <= len(claims["sub"]) <= 128:
                raise ValueError("Invalid Firebase UID")
            return claims
        except (jwt.PyJWTError, httpx.HTTPError, KeyError, TypeError) as error:
            raise ValueError("Invalid identity token") from error


class AuthStore:
    """Sessions live in the configured database, not Cloud Run's temporary disk."""

    def __init__(self, database: str):
        self.database = database
        self.postgres = database.startswith(("postgres://", "postgresql://"))

    @contextmanager
    def _connection(self) -> Iterator:
        if self.postgres:
            with psycopg.connect(self.database, connect_timeout=10) as connection:
                yield connection
        else:
            path = Path(self.database)
            path.parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(path) as connection:
                yield connection

    def _execute(self, connection, sql: str, args: tuple = ()):
        return connection.execute(sql.replace("?", "%s") if self.postgres else sql, args)

    def initialize(self) -> None:
        with self._connection() as connection:
            self._execute(connection, """
                CREATE TABLE IF NOT EXISTS auth_users (
                    uid TEXT PRIMARY KEY, email TEXT NOT NULL,
                    created_at BIGINT NOT NULL, last_seen_at BIGINT NOT NULL
                )
            """)
            self._execute(connection, """
                CREATE TABLE IF NOT EXISTS auth_sessions (
                    token_hash TEXT PRIMARY KEY,
                    uid TEXT NOT NULL REFERENCES auth_users(uid) ON DELETE CASCADE,
                    csrf_token TEXT NOT NULL,
                    expires_at BIGINT NOT NULL
                )
            """)
            self._execute(connection,
                "CREATE INDEX IF NOT EXISTS idx_auth_sessions_expiry ON auth_sessions(expires_at)")

    def create(self, uid: str, email: str) -> tuple[str, str]:
        token = secrets.token_urlsafe(48)
        csrf = secrets.token_urlsafe(32)
        now = int(time.time())
        with self._connection() as connection:
            self._execute(connection, """
                INSERT INTO auth_users(uid, email, created_at, last_seen_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(uid) DO UPDATE SET
                    email = excluded.email, last_seen_at = excluded.last_seen_at
            """, (uid, email, now, now))
            self._execute(connection, """
                INSERT INTO auth_sessions(token_hash, uid, csrf_token, expires_at)
                VALUES (?, ?, ?, ?)
            """, (hashlib.sha256(token.encode()).hexdigest(), uid, csrf, now + SESSION_SECONDS))
            self._execute(connection, "DELETE FROM auth_sessions WHERE expires_at < ?", (now,))
        return token, csrf

    def get(self, token: str) -> dict | None:
        if not token or len(token) > 256:
            return None
        with self._connection() as connection:
            row = self._execute(connection, """
                SELECT u.uid, u.email, s.csrf_token FROM auth_sessions s
                JOIN auth_users u ON u.uid = s.uid
                WHERE s.token_hash = ? AND s.expires_at > ?
            """, (hashlib.sha256(token.encode()).hexdigest(), int(time.time()))).fetchone()
        return {"uid": row[0], "email": row[1], "csrf": row[2]} if row else None

    def revoke(self, token: str) -> None:
        if not token:
            return
        with self._connection() as connection:
            self._execute(connection, "DELETE FROM auth_sessions WHERE token_hash = ?",
                          (hashlib.sha256(token.encode()).hexdigest(),))

    def delete_user(self, uid: str) -> None:
        with self._connection() as connection:
            self._execute(connection, "DELETE FROM auth_sessions WHERE uid = ?", (uid,))
            self._execute(connection, "DELETE FROM auth_users WHERE uid = ?", (uid,))
