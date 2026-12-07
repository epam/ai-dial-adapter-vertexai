import base64
import json
import logging

import pytest
from aidial_client import UserInfo

from aidial_adapter_vertexai.chat.veo.adapter import (
    _prepare_generation_config as _prepare_veo_config,
)
from aidial_adapter_vertexai.dial_api.request import ModelParameters
from aidial_adapter_vertexai.utils import gcp_labels
from aidial_adapter_vertexai.utils.gcp_labels import (
    Labels,
    _Label,
    _sanitize_labels,
    resolve_paths,
    to_labels_header,
)


def _label(key: str, value: str = "v", source: str = "src") -> _Label:
    return _Label(key=key, value_source=source, value=value)


@pytest.fixture
def user_info() -> UserInfo:
    return UserInfo(
        roles=["admin", "writer"],
        project="Blabla",
        userClaims={
            "email": "AlexChernyshov@test.com",
            "id": 15,
            "access": ["read", "write"],
        },
    )


class _FakeUser:
    def __init__(self, user_info: UserInfo | None, error: Exception | None):
        self._user_info = user_info
        self._error = error

    async def info(self) -> UserInfo:
        if self._error is not None:
            raise self._error
        assert self._user_info is not None
        return self._user_info


class _FakeDialClient:
    def __init__(
        self,
        user_info: UserInfo | None = None,
        error: Exception | None = None,
    ):
        self.user = _FakeUser(user_info, error)


class _FakePool:
    def __init__(self, client: _FakeDialClient):
        self.client = client
        self.calls: list[dict] = []

    def create_client(self, **kwargs) -> _FakeDialClient:
        self.calls.append(kwargs)
        return self.client


def _patch_dial(
    monkeypatch: pytest.MonkeyPatch,
    client: _FakeDialClient,
    dial_url: str | None = "http://dial",
) -> _FakePool:
    pool = _FakePool(client)

    async def _get_pool():
        return pool

    monkeypatch.setattr(gcp_labels, "get_dial_client_pool", _get_pool)
    monkeypatch.setattr(gcp_labels, "DIAL_URL", dial_url)
    return pool


@pytest.mark.parametrize(
    ("paths", "expected"),
    [
        (None, {}),
        ([], {}),
        ([""], {}),
        (["project"], {"project": "Blabla"}),
        (["roles.1"], {"roles.1": "writer"}),
        (["roles"], {"roles": '["admin", "writer"]'}),
        (["userClaims.id"], {"userClaims.id": "15"}),
        (["userClaims.access.0"], {"userClaims.access.0": "read"}),
    ],
)
def test_resolve_paths(
    user_info: UserInfo, paths: list[str] | None, expected: dict
):
    assert resolve_paths(user_info.model_dump(mode="json"), paths) == expected


def test_resolve_paths_logs_unresolved_path(caplog, user_info: UserInfo):
    caplog.set_level(logging.WARNING, logger="app")

    assert resolve_paths(user_info.model_dump(mode="json"), ["nope"]) == {}
    assert any("'nope'" in message for message in caplog.messages)


@pytest.mark.parametrize(
    "data",
    [
        {"roles": [], "project": None, "userClaims": None},
        {"roles": []},
    ],
)
def test_resolve_paths_skips_unset_optional_fields_silently(caplog, data: dict):
    caplog.set_level(logging.WARNING, logger="app")

    assert resolve_paths(data, ["project.name", "userClaims.email"]) == {}
    assert caplog.messages == []


def test_resolve_paths_serializes_unset_project_as_null():
    """Same as the AWS STS session tags of the Bedrock adapter."""

    data = {"roles": [], "project": None}

    assert resolve_paths(data, ["project"]) == {"project": "null"}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("best-model", "best-model"),
        ("Best_Model", "best_model"),
        ("alexchernyshov@test.com", "alexchernyshov_at_test_com"),
        ("gemini-2.5-flash", "gemini-2_5-flash"),
        ('["a", "b"]', "__a____b__"),
        ("Ünïcödé", "ünïcödé"),
        ("项目", "项目"),
        ("x²", "x²"),
        ("", ""),
    ],
)
def test_sanitize_labels_fits_the_value(value: str, expected: str):
    assert _sanitize_labels([_label("key", value)]) == {"key": expected}


def test_sanitize_labels_fits_the_key():
    assert _sanitize_labels([_label("My.Project")]) == {"my_project": "v"}


def test_sanitize_labels_truncates_to_63_chars():
    labels = _sanitize_labels([_label("k" * 100, "v" * 100)])

    assert labels == {"k" * 63: "v" * 63}


@pytest.mark.parametrize("key", ["", "1project", "_project", "-project", "@"])
def test_sanitize_labels_drops_keys_not_starting_with_a_letter(
    caplog, key: str
):
    caplog.set_level(logging.WARNING, logger="app")

    assert _sanitize_labels([_label(key, source="UserInfo.project")]) == {}
    assert any(
        "Dropped GCP labels" in message and "UserInfo.project" in message
        for message in caplog.messages
    )


def test_sanitize_labels_caps_at_32_entries(caplog):
    caplog.set_level(logging.WARNING, logger="app")

    labels = _sanitize_labels([_label(f"k{index}") for index in range(40)])

    assert list(labels) == [f"k{index}" for index in range(32)]
    assert any(
        "omitted 8 configured label(s)" in message
        for message in caplog.messages
    )


def test_sanitize_labels_postfixes_key_collisions(caplog):
    caplog.set_level(logging.WARNING, logger="app")

    labels = _sanitize_labels(
        [_label("project", "a"), _label("Project", "b"), _label("PROJECT", "c")]
    )

    assert labels == {"project": "a", "project_1": "b", "project_2": "c"}
    assert any(
        "collides with an earlier entry: Project, PROJECT" in message
        for message in caplog.messages
    )


def test_sanitize_labels_postfixes_truncated_key_collisions():
    labels = _sanitize_labels([_label("k" * 63 + "a"), _label("k" * 63 + "b")])

    assert list(labels) == ["k" * 63, "k" * 61 + "_1"]


def test_sanitize_labels_logs_changed_keys_and_values(caplog):
    caplog.set_level(logging.DEBUG, logger="app")

    _sanitize_labels([_label("Key", "Value"), _label("same", "same")])

    levels = {record.getMessage(): record.levelno for record in caplog.records}
    # A configured key is the operator's to fix, unlike a request's value
    assert levels["Sanitized GCP labels key(s): Key"] == logging.WARNING
    assert levels["Sanitized GCP labels value(s): Key"] == logging.DEBUG


def test_labels_parse(caplog):
    caplog.set_level(logging.WARNING, logger="app")

    labels = Labels.parse(
        {
            "model": "VertexAI.modelId",
            "project": "UserInfo.project",
            "user": "UserInfo.userClaims.email",
            "unknown": "Bedrock.modelId",
        }
    )

    assert labels == Labels(
        vertex_ai_model_id=["model"],
        user_info_paths=[
            ("project", "project"),
            ("user", "userClaims.email"),
        ],
    )
    assert labels.wants_user_info
    assert any(
        "Skipping GCP label 'unknown'" in message for message in caplog.messages
    )


def test_labels_without_user_info_sources():
    assert not Labels.parse({"model": "VertexAI.modelId"}).wants_user_info


def test_to_labels(user_info: UserInfo):
    labels = Labels.parse(
        {
            "project": "UserInfo.project",
            "user": "UserInfo.userClaims.email",
            "model": "VertexAI.modelId",
            "model_copy": "VertexAI.modelId",
        }
    )

    ret = labels.to_labels("gemini-2.5-flash", user_info)

    # The model labels go first, so that the entry cap never drops them
    assert list(ret.items()) == [
        ("model", "gemini-2_5-flash"),
        ("model_copy", "gemini-2_5-flash"),
        ("project", "blabla"),
        ("user", "alexchernyshov_at_test_com"),
    ]


def test_to_labels_without_a_model_id(caplog, user_info: UserInfo):
    caplog.set_level(logging.WARNING, logger="app")
    labels = Labels.parse(
        {"model": "VertexAI.modelId", "project": "UserInfo.project"}
    )

    assert labels.to_labels(None, user_info) == {"project": "blabla"}
    assert any(
        "the request carries no model id" in message
        for message in caplog.messages
    )


def test_to_labels_without_user_info():
    labels = Labels.parse(
        {"model": "VertexAI.modelId", "project": "UserInfo.project"}
    )

    assert labels.to_labels("claude", None) == {"model": "claude"}


async def test_resolve_labels_disabled(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(gcp_labels, "GCP_LABELS", {})

    assert await gcp_labels.resolve_labels("key", "claude") == {}


async def test_resolve_labels_returns_labels(
    monkeypatch: pytest.MonkeyPatch, user_info: UserInfo
):
    monkeypatch.setattr(
        gcp_labels,
        "GCP_LABELS",
        {
            "project": "UserInfo.project",
            "user": "UserInfo.userClaims.email",
            "model": "VertexAI.modelId",
        },
    )
    pool = _patch_dial(monkeypatch, _FakeDialClient(user_info=user_info))

    assert await gcp_labels.resolve_labels("key", "claude-haiku-4-5") == {
        "model": "claude-haiku-4-5",
        "project": "blabla",
        "user": "alexchernyshov_at_test_com",
    }
    assert pool.calls == [{"base_url": "http://dial", "api_key": "key"}]


async def test_resolve_labels_skips_user_info_when_not_configured(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(gcp_labels, "GCP_LABELS", {"model": "VertexAI.modelId"})
    pool = _patch_dial(monkeypatch, _FakeDialClient(error=AssertionError()))

    assert await gcp_labels.resolve_labels("key", "claude") == {
        "model": "claude"
    }
    assert pool.calls == []


@pytest.mark.parametrize(
    ("api_key", "dial_url", "client", "message"),
    [
        (None, "http://dial", _FakeDialClient(), "carries no DIAL API key"),
        ("key", None, _FakeDialClient(), "DIAL_URL env variable is not set"),
        (
            "key",
            "http://dial",
            _FakeDialClient(error=RuntimeError("boom")),
            "failed to fetch DIAL user info: RuntimeError: boom",
        ),
    ],
)
async def test_resolve_labels_keeps_other_sources_without_user_info(
    monkeypatch: pytest.MonkeyPatch,
    caplog,
    api_key: str | None,
    dial_url: str | None,
    client: _FakeDialClient,
    message: str,
):
    """Failing to get the user info never fails the request."""

    caplog.set_level(logging.WARNING, logger="app")
    monkeypatch.setattr(
        gcp_labels,
        "GCP_LABELS",
        {"model": "VertexAI.modelId", "project": "UserInfo.project"},
    )
    _patch_dial(monkeypatch, client, dial_url)

    assert await gcp_labels.resolve_labels(api_key, "claude") == {
        "model": "claude"
    }
    assert any(message in logged for logged in caplog.messages)


def test_to_labels_header():
    labels = {"project": "blabla", "user": "alexchernyshov_at_test_com"}

    header = to_labels_header(labels)

    assert list(header) == ["X-Vertex-AI-Labels"]
    assert json.loads(base64.b64decode(header["X-Vertex-AI-Labels"])) == labels


def test_to_labels_header_without_labels():
    assert to_labels_header({}) == {}


@pytest.mark.parametrize(
    ("labels", "expected"), [({}, None), ({"project": "a"}, {"project": "a"})]
)
def test_veo_passes_the_labels(labels: dict[str, str], expected: dict | None):
    config = _prepare_veo_config(ModelParameters(), None, labels)

    assert config.get("labels") == expected
