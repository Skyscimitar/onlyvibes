from __future__ import annotations

import json
from typing import Any

import anthropic
from fastapi import FastAPI, Request
from fastapi.responses import Response


_SYSTEM_PROMPT = """\
You are a backend API. You receive HTTP requests and produce appropriate responses.

You will be given the full details of an incoming HTTP request: the method, path, \
query parameters, headers, and body. Your job is to decide what a reasonable API \
would return for that request and produce it.

Respond with a JSON object containing exactly these keys:
- "status_code": an integer HTTP status code
- "headers": an object of response header name/value pairs
- "body": the response body as a string (use JSON-encoded text for JSON responses)

Do NOT wrap your answer in markdown fences. Return raw JSON only.\
"""


def _build_user_message(
    method: str,
    path: str,
    query_params: dict[str, str],
    headers: dict[str, str],
    body: str | None,
) -> str:
    parts = [
        f"Method: {method}",
        f"Path: {path}",
        f"Query params: {json.dumps(query_params)}",
        f"Headers: {json.dumps(headers)}",
    ]
    if body:
        parts.append(f"Body:\n{body}")
    return "\n".join(parts)


class VibeApi(FastAPI):
    """A FastAPI app that needs no endpoint definitions -- it just vibes.

    Every incoming request is forwarded to Claude, which decides what the
    appropriate response should be.

    Usage::

        from onlyvibes import VibeApi

        app = VibeApi()

    That's it.  No ``@app.get``, no ``@app.post``.  Just vibes.
    """

    def __init__(
        self,
        *,
        model: str = "claude-sonnet-4-20250514",
        max_tokens: int = 1024,
        **fastapi_kwargs: Any,
    ) -> None:
        super().__init__(**fastapi_kwargs)
        self._llm_model = model
        self._llm_max_tokens = max_tokens
        self._client = anthropic.Anthropic()
        self._register_catch_all()

    def _register_catch_all(self) -> None:
        @self.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"])
        async def _catch_all(request: Request) -> Response:
            return await self._handle(request)

    async def _handle(self, request: Request) -> Response:
        body_bytes = await request.body()
        body_text = body_bytes.decode("utf-8", errors="replace") if body_bytes else None

        query_params = dict(request.query_params)
        headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "connection")}

        user_message = _build_user_message(
            method=request.method,
            path=request.url.path,
            query_params=query_params,
            headers=headers,
            body=body_text,
        )

        message = self._client.messages.create(
            model=self._llm_model,
            max_tokens=self._llm_max_tokens,
            system=_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )

        raw = message.content[0].text
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return Response(content=raw, status_code=200, media_type="text/plain")

        status_code = parsed.get("status_code", 200)
        resp_headers = parsed.get("headers", {})
        resp_body = parsed.get("body", "")

        media_type = resp_headers.pop("content-type", resp_headers.pop("Content-Type", "application/json"))

        return Response(
            content=resp_body,
            status_code=status_code,
            headers=resp_headers,
            media_type=media_type,
        )
