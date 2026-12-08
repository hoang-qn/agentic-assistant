"""Cloud Tasks enqueueing and OIDC verification for document processing."""

from __future__ import annotations

import base64
from urllib.parse import quote

import httpx
import jwt

from app.gcp_api import GoogleCloudAPIError, MetadataAccessToken

_TASKS_TOKEN = MetadataAccessToken()
_TASKS_JWKS = jwt.PyJWKClient("https://www.googleapis.com/oauth2/v3/certs")


class CloudTasksQueue:
    def __init__(
        self,
        *,
        project: str,
        location: str,
        queue: str,
        target_url: str,
        service_account: str,
    ) -> None:
        self.project = project
        self.location = location
        self.queue = queue
        self.target_url = target_url.rstrip("/")
        self.service_account = service_account

    @property
    def queue_path(self) -> str:
        return f"projects/{self.project}/locations/{self.location}/queues/{self.queue}"

    def enqueue_document(self, document_id: str) -> None:
        task_url = f"{self.target_url}/internal/tasks/documents/{quote(document_id, safe='')}"
        task = {
            "dispatchDeadline": "900s",
            "httpRequest": {
                "httpMethod": "POST",
                "url": task_url,
                "headers": {"Content-Type": "application/json"},
                "body": base64.b64encode(b"{}").decode("ascii"),
                "oidcToken": {
                    "serviceAccountEmail": self.service_account,
                    "audience": self.target_url,
                },
            },
        }
        url = f"https://cloudtasks.googleapis.com/v2/{self.queue_path}/tasks"
        try:
            response = httpx.post(
                url,
                headers={"Authorization": f"Bearer {_TASKS_TOKEN.get()}"},
                json={"task": task},
                timeout=20,
            )
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise GoogleCloudAPIError("Could not enqueue document processing.") from error


def verify_cloud_tasks_oidc(
    token: str, *, audience: str, service_account: str
) -> bool:
    """Verify the Cloud Tasks Google-issued ID token and expected caller identity."""

    if not token or len(token) > 16_384:
        return False
    try:
        signing_key = _TASKS_JWKS.get_signing_key_from_jwt(token).key
        claims = jwt.decode(
            token,
            signing_key,
            algorithms=["RS256"],
            audience=audience.rstrip("/"),
            issuer=["https://accounts.google.com", "accounts.google.com"],
            options={"require": ["exp", "iat", "aud", "iss", "email"]},
            leeway=30,
        )
    except (jwt.PyJWTError, httpx.HTTPError, ValueError, TypeError):
        return False
    return claims.get("email") == service_account and claims.get("email_verified") is True
