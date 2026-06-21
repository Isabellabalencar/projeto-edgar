"""Tests for YouTube ID extraction and the metadata filter builder."""

import pytest

from app.youtube import extract_video_id
from app.query import build_metadata_filter, format_chat_history


@pytest.mark.parametrize(
    "value",
    [
        "dQw4w9WgXcQ",
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtu.be/dQw4w9WgXcQ",
        "https://www.youtube.com/embed/dQw4w9WgXcQ",
        "https://www.youtube.com/shorts/dQw4w9WgXcQ",
    ],
)
def test_extract_video_id(value):
    assert extract_video_id(value) == "dQw4w9WgXcQ"


def test_extract_video_id_invalid():
    with pytest.raises(ValueError):
        extract_video_id("https://example.com/not-a-video")


def test_filter_public_only():
    f = build_metadata_filter(access_level="public")
    assert f == {"access_level": {"$eq": "public"}}


def test_filter_premium_includes_public():
    f = build_metadata_filter(access_level="premium")
    assert f == {"access_level": {"$in": ["premium", "public"]}}


def test_filter_combines_with_and():
    f = build_metadata_filter(access_level="public", source_type="youtube", video_id="abc")
    assert f["$and"] == [
        {"source_type": {"$eq": "youtube"}},
        {"video_id": {"$eq": "abc"}},
        {"access_level": {"$eq": "public"}},
    ]


def test_format_chat_history_empty():
    assert format_chat_history([]) == "No previous conversation."


def test_format_chat_history_pairs():
    history = [
        {"role": "user", "content": "olá"},
        {"role": "assistant", "content": "viva"},
    ]
    assert format_chat_history(history) == "User: olá\nAssistant: viva"
