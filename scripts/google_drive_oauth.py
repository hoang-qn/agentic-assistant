"""Create a Drive-readonly OAuth refresh token for the Cloud Run MCP integration."""

from __future__ import annotations

import json
import os
import secrets
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

REDIRECT_URI = "http://localhost:8765/callback"
SCOPE = "https://www.googleapis.com/auth/drive.readonly"
TOKEN_PATH = Path(".secrets/google-drive-refresh-token")


def main() -> int:
    client_id = os.environ.get("GOOGLE_DRIVE_CLIENT_ID", "").strip()
    client_secret = os.environ.get("GOOGLE_DRIVE_CLIENT_SECRET", "").strip()
    if not client_id or not client_secret:
        print("Set GOOGLE_DRIVE_CLIENT_ID and GOOGLE_DRIVE_CLIENT_SECRET first.", file=sys.stderr)
        return 2

    state = secrets.token_urlsafe(32)
    callback: dict[str, str] = {}

    class CallbackHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            params = urllib.parse.parse_qs(parsed.query)
            if parsed.path != "/callback":
                self.send_error(404)
                return
            if params.get("state", [""])[0] != state:
                callback["error"] = "OAuth state did not match."
                self.send_error(400, "OAuth state did not match.")
                return
            if params.get("error"):
                callback["error"] = params["error"][0]
            else:
                callback["code"] = params.get("code", [""])[0]
            self.send_response(200 if callback.get("code") else 400)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(
                b"Google Drive authorization received. You can close this tab."
                if callback.get("code") else b"Authorization failed. Return to the terminal."
            )

        def log_message(self, _format: str, *_args: object) -> None:
            return

    authorize_url = "https://accounts.google.com/o/oauth2/v2/auth?" + urllib.parse.urlencode({
        "client_id": client_id,
        "redirect_uri": REDIRECT_URI,
        "response_type": "code",
        "scope": SCOPE,
        "access_type": "offline",
        "prompt": "consent",
        "state": state,
    })

    try:
        server = HTTPServer(("localhost", 8765), CallbackHandler)
    except OSError as error:
        print(f"Could not open the local OAuth callback: {error}", file=sys.stderr)
        return 2

    print("Opening Google sign-in for the Drive read-only scope...")
    webbrowser.open(authorize_url)
    server.timeout = 180
    deadline = time.monotonic() + 180
    try:
        while not callback and time.monotonic() < deadline:
            server.handle_request()
    finally:
        server.server_close()
    if not callback.get("code"):
        print(f"Google authorization failed: {callback.get('error', 'timed out or no code')}.",
              file=sys.stderr)
        return 1

    form = urllib.parse.urlencode({
        "client_id": client_id,
        "client_secret": client_secret,
        "code": callback["code"],
        "grant_type": "authorization_code",
        "redirect_uri": REDIRECT_URI,
    }).encode()
    request = urllib.request.Request(
        "https://oauth2.googleapis.com/token",
        data=form,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            token_data = json.load(response)
    except (urllib.error.URLError, json.JSONDecodeError) as error:
        print(f"Could not exchange the authorization code: {type(error).__name__}.",
              file=sys.stderr)
        return 1
    refresh_token = token_data.get("refresh_token")
    if not isinstance(refresh_token, str) or not refresh_token:
        print("Google returned no refresh token. Revoke the app's access and retry consent.",
              file=sys.stderr)
        return 1

    TOKEN_PATH.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    TOKEN_PATH.parent.chmod(0o700)
    token_fd = os.open(TOKEN_PATH, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(token_fd, "w", encoding="utf-8") as token_file:
        token_file.write(refresh_token)
    TOKEN_PATH.chmod(0o600)
    print(f"Saved the refresh token to {TOKEN_PATH}; token value was not printed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
