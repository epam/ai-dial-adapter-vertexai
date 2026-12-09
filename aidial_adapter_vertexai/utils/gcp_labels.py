import base64
import json
import unicodedata
from collections.abc import Container
from dataclasses import dataclass
from typing import Any, ClassVar, Self

from aidial_client import UserInfo

from aidial_adapter_vertexai.clients import get_dial_client_pool
from aidial_adapter_vertexai.dial_api.storage import DIAL_URL
from aidial_adapter_vertexai.utils.env import get_str_dict
from aidial_adapter_vertexai.utils.log_config import app_logger as log

# The labels to pass, as a JSON object mapping the GCP label key to the value
# source to take it from, e.g.
# {"model": "Vertex.modelId", "project": "UserInfo.project"}.
# Setting it enables the feature.
GCP_LABELS = get_str_dict("GCP_LABELS")

# The header carrying the labels of the partner models (Claude, Mistral)
LABELS_HEADER_NAME = "X-Vertex-AI-Labels"

# GCP label constraints:
# https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/add-labels-to-api-calls
# The Google models accept up to 64 labels, the partner models up to 32.
_MAX_ENTRIES = 32
_MAX_KEY_LEN = 63
_MAX_VALUE_LEN = 63

# GCP allows lowercase letters, numeric characters, underscores and dashes,
# international characters included. A key must also start with a lowercase
# letter or an international character. GCP validates the partner model
# labels against [\p{Ll}\p{Lo}\p{N}_-]{0,63}, where Ll = lowercase letters,
# Lo = other letters (e.g. CJK) and N = numbers (Nd, Nl, No).
_ALLOWED_LABEL_CATEGORIES = frozenset({"Ll", "Lo", "Nd", "Nl", "No"})
_KEY_START_CATEGORIES = frozenset({"Ll", "Lo"})
_ALLOWED_LABEL_CHARS = frozenset("_-")
_LABEL_CHAR_PLACEHOLDER = "_"
# Spelled out, so that an email stays readable, e.g. user_at_example_com.
_AT_REPLACEMENT = "_at_"

# The DIAL user info fields declared optional by the DIAL API
_OPTIONAL_FIELDS = frozenset({"userClaims", "project"})


@dataclass(frozen=True)
class _Label:
    key: str
    value_source: str
    value: str


def _get_element_at_path(node: Any, path: str) -> Any:
    for segment in path.split("."):
        if isinstance(node, dict):
            node = node[segment]
        elif isinstance(node, list):
            node = node[int(segment)]
        else:
            raise TypeError(f"cannot index into {type(node).__name__}")
    return node


def _is_unset_optional_field(data: dict[str, Any], path: str) -> bool:
    field = path.split(".", 1)[0]
    return field in _OPTIONAL_FIELDS and data.get(field) is None


def resolve_paths(
    data: dict[str, Any], paths: list[str] | None = None
) -> dict[str, str]:
    if not paths:
        return {}

    result: dict[str, str] = {}
    for path in paths:
        if not path:
            continue
        try:
            element = _get_element_at_path(data, path)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            if _is_unset_optional_field(data, path):
                continue
            log.warning(
                f"Skipping unresolved GCP labels path "
                f"{path!r}: {type(exc).__name__}: {exc}"
            )
            continue
        result[path] = (
            element if isinstance(element, str) else json.dumps(element)
        )
    return result


def _format_labels(labels: list[str]) -> str:
    return ", ".join(labels)


def _sanitize_chars(value: str) -> str:
    """
    Lowercases the value and replaces the characters GCP rejects.
    """

    return "".join(
        char
        if char in _ALLOWED_LABEL_CHARS
        or unicodedata.category(char) in _ALLOWED_LABEL_CATEGORIES
        else _LABEL_CHAR_PLACEHOLDER
        for char in value.lower().replace("@", _AT_REPLACEMENT)
    )


def _is_valid_key(key: str) -> bool:
    return bool(key) and unicodedata.category(key[0]) in _KEY_START_CATEGORIES


def _dedupe_key(key: str, taken: Container[str]) -> str:
    """
    Postfixes a key that sanitization or truncation made collide with an
    earlier one, keeping it within the length limit.
    """

    for index in range(1, _MAX_ENTRIES + 1):
        postfix = f"_{index}"
        candidate = f"{key[: _MAX_KEY_LEN - len(postfix)]}{postfix}"
        if candidate not in taken:
            return candidate

    return key


def _sanitize_labels(labels: list[_Label]) -> dict[str, str]:
    ret: dict[str, str] = {}
    changed_keys: list[str] = []
    changed_values: list[str] = []
    invalid_keys: list[str] = []
    collisions: list[str] = []

    for index, label in enumerate(labels):
        if len(ret) >= _MAX_ENTRIES:
            omitted = [omitted_label.key for omitted_label in labels[index:]]
            log.warning(
                f"GCP labels entry cap reached; "
                f"omitted {len(omitted)} configured label(s): "
                f"{_format_labels(omitted)}"
            )
            break

        key, value = label.key, label.value
        safe_key = _sanitize_chars(key)[:_MAX_KEY_LEN]
        safe_value = _sanitize_chars(value)[:_MAX_VALUE_LEN]

        if safe_key != key:
            changed_keys.append(key)
        if safe_value != value:
            changed_values.append(key)
        if not _is_valid_key(safe_key):
            # The key may be empty, so the value source goes along with it.
            invalid_keys.append(f"{key!r} ({label.value_source})")
            continue
        if safe_key in ret:
            collisions.append(key)
            safe_key = _dedupe_key(safe_key, ret)

        ret[safe_key] = safe_value

    if changed_keys:
        log.warning(
            f"Sanitized GCP labels key(s): {_format_labels(changed_keys)}"
        )
    if changed_values:
        # Unlike the configured keys, the values are expected to be sanitized:
        # model ids, emails and the like rarely fit the GCP constraints as-is.
        log.debug(
            f"Sanitized GCP labels value(s): {_format_labels(changed_values)}"
        )
    if invalid_keys:
        log.warning(
            f"Dropped GCP labels whose key doesn't start with a lowercase "
            f"letter: {_format_labels(invalid_keys)}"
        )
    if collisions:
        log.warning(
            f"Postfixed GCP labels whose sanitized key "
            f"collides with an earlier entry: {_format_labels(collisions)}"
        )

    return ret


@dataclass
class Labels:
    vertex_ai_model_id: list[str]
    user_info_paths: list[tuple[str, str]]

    _VERTEX_AI_MODEL_ID: ClassVar[str] = "Vertex.modelId"
    _USER_INFO_PREFIX: ClassVar[str] = "UserInfo."

    @classmethod
    def parse(cls, labels: dict[str, str]) -> Self:
        vertex_ai_model_id: list[str] = []
        user_info_paths: list[tuple[str, str]] = []

        for label_key, value_source in labels.items():
            if value_source == cls._VERTEX_AI_MODEL_ID:
                vertex_ai_model_id.append(label_key)
            elif value_source.startswith(cls._USER_INFO_PREFIX):
                user_info_paths.append(
                    (
                        label_key,
                        value_source.removeprefix(cls._USER_INFO_PREFIX),
                    )
                )
            else:
                log.warning(
                    f"Skipping GCP label {label_key!r}: unknown value "
                    f"source {value_source!r}; expected "
                    f"{cls._VERTEX_AI_MODEL_ID} or {cls._USER_INFO_PREFIX}<path>"
                )

        return cls(
            vertex_ai_model_id=vertex_ai_model_id,
            user_info_paths=user_info_paths,
        )

    @property
    def wants_user_info(self) -> bool:
        return bool(self.user_info_paths)

    def to_labels(
        self, vertex_ai_model_id: str | None, user_info: UserInfo | None
    ) -> dict[str, str]:
        labels: list[_Label] = []

        if vertex_ai_model_id is not None:
            labels.extend(
                _Label(key, self._VERTEX_AI_MODEL_ID, vertex_ai_model_id)
                for key in self.vertex_ai_model_id
            )
        elif self.vertex_ai_model_id:
            log.warning(
                f"Skipping the {self._VERTEX_AI_MODEL_ID} GCP label(s); "
                f"the request carries no model id: "
                f"{_format_labels(self.vertex_ai_model_id)}"
            )

        if user_info is not None:
            resolved = resolve_paths(
                user_info.model_dump(mode="json"),
                [path for _, path in self.user_info_paths],
            )
            labels.extend(
                _Label(key, f"{self._USER_INFO_PREFIX}{path}", resolved[path])
                for key, path in self.user_info_paths
                if path in resolved
            )

        ret = _sanitize_labels(labels)
        log.debug(f"Built GCP labels: {ret}")
        return ret


async def _fetch_user_info(api_key: str | None) -> UserInfo | None:
    if api_key is None:
        log.warning(
            "Skipping UserInfo GCP labels; the request carries no DIAL API key"
        )
        return None

    if DIAL_URL is None:
        log.warning(
            "Skipping UserInfo GCP labels; DIAL_URL env variable is not set"
        )
        return None

    pool = await get_dial_client_pool()
    dial_client = pool.create_client(base_url=DIAL_URL, api_key=api_key)

    try:
        return await dial_client.user.info()
    except Exception as exc:
        log.warning(
            f"Skipping UserInfo GCP labels; "
            f"failed to fetch DIAL user info: {type(exc).__name__}: {exc}"
        )
        return None


async def resolve_labels(
    api_key: str | None, vertex_ai_model_id: str | None
) -> dict[str, str]:
    if not GCP_LABELS:
        return {}

    labels = Labels.parse(GCP_LABELS)
    user_info = (
        await _fetch_user_info(api_key) if labels.wants_user_info else None
    )

    return labels.to_labels(vertex_ai_model_id, user_info)


def to_labels_header(labels: dict[str, str]) -> dict[str, str] | None:
    """
    Encodes the labels the way the partner models expect them:
    a base64-encoded JSON object.
    """

    if not labels:
        return None

    encoded = base64.b64encode(json.dumps(labels).encode()).decode()
    return {LABELS_HEADER_NAME: encoded}
