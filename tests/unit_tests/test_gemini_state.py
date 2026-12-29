import logging

import pytest
from google.genai.types import Content as GenAIContent
from google.genai.types import Part as GenAIPart

from aidial_adapter_vertexai.chat.gemini.state import MessageState

_SIGNATURE = b"signature"
_IMAGE = b"image"
_IMAGE_SIGNATURE = b"image_signature"


def _content(*parts: GenAIPart) -> GenAIContent:
    return GenAIContent(role="model", parts=list(parts))


def _function_call(name: str) -> GenAIPart:
    return GenAIPart.from_function_call(name=name, args={})


def test_signature_is_attached_to_the_first_function_call():
    state = MessageState()
    state.set_thought_signature(_SIGNATURE)

    content = _content(
        GenAIPart.from_text(text="text"),
        _function_call("first"),
        _function_call("second"),
    )
    state.update_content(content)

    parts = content.parts or []
    assert [part.thought_signature for part in parts] == [
        None,
        _SIGNATURE,
        None,
    ]


def test_signature_is_attached_to_the_last_part_when_no_function_calls():
    state = MessageState()
    state.set_thought_signature(_SIGNATURE)

    content = _content(
        GenAIPart.from_text(text="first"),
        GenAIPart.from_text(text="last"),
    )
    state.update_content(content)

    parts = content.parts or []
    assert [part.thought_signature for part in parts] == [None, _SIGNATURE]


def test_validation_is_disabled_when_signature_is_missing():
    content = _content(
        _function_call("first"),
        _function_call("second"),
    )
    MessageState().update_content(content)

    parts = content.parts or []
    assert [part.thought_signature for part in parts] == [
        b"skip_thought_signature_validator",
        None,
    ]


_WARNING = "Cannot find thought_signature for a function call block"


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and _WARNING in record.getMessage()
    ]


@pytest.mark.parametrize(
    "state",
    [
        MessageState(),
        # State of a message produced by a foreign application
        MessageState.model_validate({"foreign": "state"}),
        MessageState.model_validate({}),
    ],
)
def test_no_warning_for_empty_state(
    state: MessageState, caplog: pytest.LogCaptureFixture
):
    content = _content(_function_call("first"))
    with caplog.at_level(logging.WARNING):
        state.update_content(content)

    parts = content.parts or []
    assert parts[0].thought_signature == b"skip_thought_signature_validator"
    assert _warnings(caplog) == []


def test_warning_for_non_empty_state_without_signature(
    caplog: pytest.LogCaptureFixture,
):
    state = MessageState()
    state.set_image_thought_signature(_IMAGE, _IMAGE_SIGNATURE)

    content = _content(_function_call("first"))
    with caplog.at_level(logging.WARNING):
        state.update_content(content)

    parts = content.parts or []
    assert parts[0].thought_signature == b"skip_thought_signature_validator"
    assert len(_warnings(caplog)) == 1


def test_is_empty():
    assert MessageState().is_empty()

    with_signature = MessageState()
    with_signature.set_thought_signature(_SIGNATURE)
    assert not with_signature.is_empty()

    with_image = MessageState()
    with_image.set_image_thought_signature(_IMAGE, _IMAGE_SIGNATURE)
    assert not with_image.is_empty()


def test_empty_content_is_left_intact():
    state = MessageState()
    state.set_thought_signature(_SIGNATURE)

    content = _content()
    state.update_content(content)

    assert content.parts == []


def _image(data: bytes = _IMAGE) -> GenAIPart:
    return GenAIPart.from_bytes(data=data, mime_type="image/png")


def test_image_signature_is_attached_to_the_matching_image():
    state = MessageState()
    state.set_thought_signature(_SIGNATURE)
    state.set_image_thought_signature(_IMAGE, _IMAGE_SIGNATURE)

    # Attachments are placed before the text
    content = _content(_image(), GenAIPart.from_text(text="text"))
    state.update_content(content)

    parts = content.parts or []
    assert [part.thought_signature for part in parts] == [
        _IMAGE_SIGNATURE,
        _SIGNATURE,
    ]


def test_image_signatures_are_matched_by_image_data():
    state = MessageState()
    state.set_image_thought_signature(b"first", b"first_signature")
    state.set_image_thought_signature(b"second", b"second_signature")

    content = _content(
        _image(b"second"),
        _image(b"unknown"),
        _image(b"first"),
        GenAIPart.from_text(text=" "),
    )
    state.update_content(content)

    parts = content.parts or []
    assert [part.thought_signature for part in parts] == [
        b"second_signature",
        None,
        b"first_signature",
        None,
    ]


def test_image_signatures_survive_state_serialization():
    state = MessageState()
    state.set_thought_signature(_SIGNATURE)
    state.set_image_thought_signature(_IMAGE, _IMAGE_SIGNATURE)

    restored = MessageState.model_validate(state.to_json())

    content = _content(_image(), GenAIPart.from_text(text="text"))
    restored.update_content(content)

    parts = content.parts or []
    assert [part.thought_signature for part in parts] == [
        _IMAGE_SIGNATURE,
        _SIGNATURE,
    ]


def test_state_without_image_signatures_leaves_images_intact():
    # State saved by the previous versions of the adapter
    state = MessageState.model_validate({})

    content = _content(_image(), GenAIPart.from_text(text="text"))
    state.update_content(content)

    parts = content.parts or []
    assert [part.thought_signature for part in parts] == [None, None]


def test_image_signature_is_not_overwritten_in_image_only_content():
    state = MessageState()
    state.set_thought_signature(_SIGNATURE)
    state.set_image_thought_signature(_IMAGE, _IMAGE_SIGNATURE)

    content = _content(_image())
    state.update_content(content)

    parts = content.parts or []
    assert [part.thought_signature for part in parts] == [_IMAGE_SIGNATURE]
