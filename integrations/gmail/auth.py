"""Gmail OAuth authentication.

Loads OAuth client credentials from credentials/credentials.json, runs the
installed-app consent flow when needed, and caches the resulting token in
credentials/token.json. Tokens are reused across runs and refreshed
automatically when expired.

Never commit credentials/ — both files contain secrets.
"""

from __future__ import annotations

import logging
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CREDENTIALS_DIR = PROJECT_ROOT / "credentials"
CLIENT_SECRETS_FILE = CREDENTIALS_DIR / "credentials.json"
TOKEN_FILE = CREDENTIALS_DIR / "token.json"

SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.compose",
    "https://www.googleapis.com/auth/gmail.modify",
]


def get_credentials() -> Credentials:
    """Return valid Gmail OAuth credentials, running the consent flow if needed.

    Reuses credentials/token.json when present; refreshes the access token
    automatically when it has expired. Raises RuntimeError if the OAuth
    client secrets file is missing.
    """
    if not CLIENT_SECRETS_FILE.exists():
        raise RuntimeError(
            f"OAuth client secrets not found at {CLIENT_SECRETS_FILE}. "
            "Download it from Google Cloud Console and place it there."
        )

    creds: Credentials | None = None
    if TOKEN_FILE.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), SCOPES)

    if creds and creds.expired and creds.refresh_token:
        logger.info("Refreshing expired Gmail token")
        creds.refresh(Request())
    elif not creds or not creds.valid:
        logger.info("Running Gmail OAuth consent flow")
        flow = InstalledAppFlow.from_client_secrets_file(
            str(CLIENT_SECRETS_FILE), SCOPES
        )
        creds = flow.run_local_server(port=0)

    TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    TOKEN_FILE.write_text(creds.to_json())
    return creds
