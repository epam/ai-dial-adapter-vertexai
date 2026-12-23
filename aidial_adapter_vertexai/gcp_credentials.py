"""
The process-wide GCP credentials shared by all the Vertex AI clients.

The SDKs (google-genai, anthropic, mistralai) refresh the token in the request
path once it's about to expire, which may take up to 20 s with IAM Credentials.
Here the token is refreshed in the background well before that, so that the
SDKs always find it valid.
"""

import asyncio
import datetime
from dataclasses import dataclass

import google.auth
from google.auth.credentials import Credentials
from google.auth.transport.requests import Request

from aidial_adapter_vertexai.aws_credentials import maybe_make_aws_credentials
from aidial_adapter_vertexai.utils.cache import cache
from aidial_adapter_vertexai.utils.log_config import app_logger as log

_SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]

# How long before the expiry to refresh the token. The SDKs refresh it
# themselves only 3 min 45 s before the expiry.
REFRESH_LEAD = datetime.timedelta(minutes=15)
_MIN_REFRESH_DELAY = datetime.timedelta(seconds=30)
_RETRY_DELAYS = (10.0, 20.0, 40.0, 60.0)


@dataclass
class _SharedCredentials:
    credentials: Credentials
    refresher: asyncio.Task[None] | None


def _utcnow() -> datetime.datetime:
    # google-auth keeps the expiry as a naive UTC datetime
    return datetime.datetime.now(datetime.UTC).replace(tzinfo=None)


def _load_credentials() -> Credentials:
    if (creds := maybe_make_aws_credentials()) is not None:
        return creds
    creds, _ = google.auth.default(scopes=_SCOPES)
    return creds


async def _refresh(creds: Credentials) -> None:
    await asyncio.to_thread(creds.refresh, Request())


def _next_refresh_delay(creds: Credentials) -> float:
    assert creds.expiry is not None
    delay = creds.expiry - REFRESH_LEAD - _utcnow()
    return max(delay, _MIN_REFRESH_DELAY).total_seconds()


async def _refresh_with_retries(creds: Credentials) -> None:
    attempt = 0
    while True:
        try:
            await _refresh(creds)
            log.debug(f"Refreshed GCP credentials, expiry: {creds.expiry}")
            return
        except Exception as e:
            log.warning(
                f"Failed to refresh GCP credentials "
                f"(attempt {attempt + 1}): {type(e).__name__}: {e}"
            )
            # If it keeps failing, the SDKs refresh the token themselves
            # in the request path once it's about to expire.
            await asyncio.sleep(
                _RETRY_DELAYS[min(attempt, len(_RETRY_DELAYS) - 1)]
            )
            attempt += 1


async def _refresh_periodically(creds: Credentials) -> None:
    while True:
        await asyncio.sleep(_next_refresh_delay(creds))
        await _refresh_with_retries(creds)


async def _stop_refresher(shared: _SharedCredentials) -> None:
    if shared.refresher is not None:
        shared.refresher.cancel()


@cache(_stop_refresher)
async def _get_shared_credentials() -> _SharedCredentials:
    creds = await asyncio.to_thread(_load_credentials)
    if not creds.valid:
        await _refresh(creds)
    refresher = (
        asyncio.create_task(_refresh_periodically(creds))
        if creds.expiry is not None
        else None
    )
    return _SharedCredentials(credentials=creds, refresher=refresher)


async def get_gcp_credentials() -> Credentials:
    return (await _get_shared_credentials()).credentials


async def close_gcp_credentials() -> None:
    await _get_shared_credentials.clear()
