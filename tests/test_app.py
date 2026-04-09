import json
from unittest.mock import MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from onlyvibes import VibeApi


def _mock_response(body: dict, status_code: int = 200, headers: dict | None = None):
    """Create a mock Anthropic message response."""
    payload = {
        "status_code": status_code,
        "headers": headers or {"Content-Type": "application/json"},
        "body": json.dumps(body),
    }
    message = MagicMock()
    message.content = [MagicMock(text=json.dumps(payload))]
    return message


@pytest.fixture
def app():
    with patch("onlyvibes.app.anthropic.Anthropic") as mock_cls:
        instance = mock_cls.return_value
        instance.messages.create.return_value = _mock_response(
            {"pets": [{"name": "Buddy", "type": "dog"}]}
        )
        vibes = VibeApi()
        vibes._mock_client = instance
        yield vibes


@pytest.mark.asyncio
async def test_get_request(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/pets")

    assert resp.status_code == 200
    assert resp.json() == {"pets": [{"name": "Buddy", "type": "dog"}]}

    call_args = app._mock_client.messages.create.call_args
    user_msg = call_args.kwargs["messages"][0]["content"]
    assert "Method: GET" in user_msg
    assert "Path: /pets" in user_msg


@pytest.mark.asyncio
async def test_post_request_with_body(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/pets", json={"name": "Whiskers", "type": "cat"})

    assert resp.status_code == 200
    call_args = app._mock_client.messages.create.call_args
    user_msg = call_args.kwargs["messages"][0]["content"]
    assert "Method: POST" in user_msg
    assert "Whiskers" in user_msg


@pytest.mark.asyncio
async def test_query_params_forwarded(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/search", params={"q": "golden retriever"})

    assert resp.status_code == 200
    call_args = app._mock_client.messages.create.call_args
    user_msg = call_args.kwargs["messages"][0]["content"]
    assert "golden retriever" in user_msg


@pytest.mark.asyncio
async def test_non_json_llm_response():
    with patch("onlyvibes.app.anthropic.Anthropic") as mock_cls:
        instance = mock_cls.return_value
        message = MagicMock()
        message.content = [MagicMock(text="Just some plain text")]
        instance.messages.create.return_value = message

        app = VibeApi()
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/oops")

    assert resp.status_code == 200
    assert resp.text == "Just some plain text"
