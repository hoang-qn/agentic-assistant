"""Small authenticated REST clients for Google APIs used by Cloud Run."""

from __future__ import annotations

import threading
import time
from urllib.parse import quote

import httpx


class GoogleCloudAPIError(RuntimeError):
    """Raised when a configured Google Cloud API operation fails."""


class MetadataAccessToken:
    """Cache a short-lived access token from the Cloud Run metadata server."""

    METADATA_URL = (
        "http://metadata.google.internal/computeMetadata/v1/instance/"
        "service-accounts/default/token"
    )

    def __init__(self) -> None:
        self._token: str | None = None
        self._expires_at = 0.0
        self._lock = threading.Lock()

    def get(self) -> str:
        with self._lock:
            if self._token and time.monotonic() < self._expires_at - 60:
                return self._token
            try:
                response = httpx.get(
                    self.METADATA_URL,
                    params={"scopes": "https://www.googleapis.com/auth/cloud-platform"},
                    headers={"Metadata-Flavor": "Google"},
                    timeout=5,
                )
                response.raise_for_status()
                payload = response.json()
                token = payload.get("access_token")
                expires_in = int(payload.get("expires_in", 0))
                if not isinstance(token, str) or not token or expires_in <= 0:
                    raise ValueError("Metadata server returned an invalid token response.")
            except (httpx.HTTPError, ValueError, TypeError) as error:
                raise GoogleCloudAPIError(
                    "Could not obtain a Cloud Run service-account access token."
                ) from error
            self._token = token
            self._expires_at = time.monotonic() + expires_in
            return token


_ACCESS_TOKEN = MetadataAccessToken()


class GCSObjectStore:
    """Store private document objects in a Google Cloud Storage bucket."""

    def __init__(self, bucket: str) -> None:
        self.bucket = bucket

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {_ACCESS_TOKEN.get()}"}

    def upload(self, object_name: str, contents: bytes) -> None:
        url = f"https://storage.googleapis.com/upload/storage/v1/b/{self.bucket}/o"
        try:
            response = httpx.post(
                url,
                params={"uploadType": "media", "name": object_name},
                content=contents,
                headers={**self._headers(), "Content-Type": "application/octet-stream"},
                timeout=120,
            )
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise GoogleCloudAPIError("Could not upload the document to Cloud Storage.") from error

    def download(self, object_name: str) -> bytes | None:
        encoded_name = quote(object_name, safe="")
        url = (
            f"https://storage.googleapis.com/storage/v1/b/{self.bucket}/o/"
            f"{encoded_name}"
        )
        try:
            response = httpx.get(
                url, params={"alt": "media"}, headers=self._headers(), timeout=120
            )
            if response.status_code == 404:
                return None
            response.raise_for_status()
            return response.content
        except httpx.HTTPError as error:
            raise GoogleCloudAPIError("Could not read the document from Cloud Storage.") from error

    def delete(self, object_name: str) -> None:
        encoded_name = quote(object_name, safe="")
        url = (
            f"https://storage.googleapis.com/storage/v1/b/{self.bucket}/o/"
            f"{encoded_name}"
        )
        try:
            response = httpx.delete(url, headers=self._headers(), timeout=30)
            if response.status_code != 404:
                response.raise_for_status()
        except httpx.HTTPError as error:
            raise GoogleCloudAPIError(
                "Could not delete the document from Cloud Storage."
            ) from error
