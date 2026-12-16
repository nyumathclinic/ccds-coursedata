"""Gmail drafts through the Gmail API (scope gmail.compose: drafts only, nothing is sent).

Uses the same OAuth client secret as ``dataset drive``
(``~/Library/Application Support/coursedata/google-client-secret.json``) but keeps its own token,
``google-gmail-token.json``, so the Drive token and its scope are untouched. The first use opens
a browser for consent; run it by hand once before scheduling anything that drafts mail.
"""

from __future__ import annotations

import base64
from email.message import EmailMessage
import os
from pathlib import Path
from typing import Any

from platformdirs import user_config_path

try:
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build

    GMAIL_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the course repo's dependencies
    GMAIL_AVAILABLE = False

SCOPES = ["https://www.googleapis.com/auth/gmail.compose"]


def _config_dir() -> Path:
    return Path(user_config_path("coursedata", appauthor="coursedata"))


def token_path() -> Path:
    return Path(os.getenv("GOOGLE_GMAIL_TOKEN_PATH") or _config_dir() / "google-gmail-token.json")


def client_secret_path() -> Path:
    return Path(
        os.getenv("GOOGLE_DRIVE_CLIENT_SECRET_PATH") or _config_dir() / "google-client-secret.json"
    )


def load_credentials(interactive: bool = True) -> Any:
    """Gmail credentials, refreshing or (if ``interactive``) running the consent flow."""
    if not GMAIL_AVAILABLE:
        raise RuntimeError(
            "Google API libraries are not installed (google-api-python-client, google-auth-oauthlib)."
        )
    tok = token_path()
    creds = Credentials.from_authorized_user_file(str(tok), SCOPES) if tok.exists() else None
    if creds and creds.valid:
        return creds
    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
    else:
        if not interactive:
            raise RuntimeError(f"No usable Gmail token at {tok}; run once by hand to authorize.")
        secret = client_secret_path()
        if not secret.exists():
            raise RuntimeError(f"Google OAuth client secret not found at {secret}")
        creds = InstalledAppFlow.from_client_secrets_file(str(secret), SCOPES).run_local_server(
            port=0
        )
    tok.parent.mkdir(parents=True, exist_ok=True)
    tok.write_text(creds.to_json(), encoding="utf-8")
    tok.chmod(0o600)
    return creds


def build_message(to: str, subject: str, body: str, cc: str | None = None) -> EmailMessage:
    msg = EmailMessage()
    msg["To"] = to
    if cc:
        msg["Cc"] = cc
    msg["Subject"] = subject
    msg.set_content(body)
    return msg


class GmailDrafter:
    """Creates drafts in the authorized user's mailbox."""

    def __init__(self, service: Any = None, interactive: bool = True):
        self._service = service
        self._interactive = interactive

    @property
    def service(self) -> Any:
        if self._service is None:
            creds = load_credentials(self._interactive)
            self._service = build("gmail", "v1", credentials=creds, cache_discovery=False)
        return self._service

    def create(self, msg: EmailMessage) -> str:
        """Save ``msg`` as a draft; return the draft ID."""
        raw = base64.urlsafe_b64encode(msg.as_bytes()).decode()
        draft = (
            self.service.users()
            .drafts()
            .create(userId="me", body={"message": {"raw": raw}})
            .execute()
        )
        return draft["id"]
