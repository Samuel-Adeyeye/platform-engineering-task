
import os
import json
import secrets

from contextlib import asynccontextmanager
from pathlib import Path

import httpx

from fastapi import FastAPI, Request
from fastapi.responses import (
    Response,
    JSONResponse,
    StreamingResponse,
    FileResponse
)
from fastapi.staticfiles import StaticFiles


# --------------------------------------------------
# Configuration
# --------------------------------------------------

MESH_API_KEY = os.environ["MESH_API_KEY"]
VLLM_API_KEY = os.environ["VLLM_API_KEY"]

VLLM_BASE_URL = os.getenv(
    "VLLM_BASE_URL",
    "http://vllm:8000"
)

STATIC_DIR = Path(__file__).parent / "static"


# --------------------------------------------------
# OpenAI-compatible error response
# --------------------------------------------------

def error_response(
    status_code: int,
    message: str,
    error_type: str,
    code: str
):
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": error_type,
                "param": None,
                "code": code
            }
        }
    )


# --------------------------------------------------
# Application lifecycle
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.client = httpx.AsyncClient(
        base_url=VLLM_BASE_URL,
        timeout=httpx.Timeout(
            connect=10.0,
            read=None,
            write=30.0,
            pool=10.0
        )
    )

    yield

    await app.state.client.aclose()


app = FastAPI(
    title="Terrifix Mesh Gateway",
    version="0.1.0",
    lifespan=lifespan
)

app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIR),
    name="static"
)


# --------------------------------------------------
# Authentication
# --------------------------------------------------

class AuthenticationError(Exception):
    pass


@app.exception_handler(AuthenticationError)
async def authentication_error_handler(
    request: Request,
    exc: AuthenticationError
):
    return error_response(
        401,
        "Invalid or missing API key.",
        "authentication_error",
        "invalid_api_key"
    )


def verify_client_key(request: Request):

    authorization = request.headers.get(
        "authorization", ""
    )

    scheme, separator, token = authorization.partition(" ")

    if (
        not separator
        or scheme.lower() != "bearer"
        or not secrets.compare_digest(
            token,
            MESH_API_KEY
        )
    ):
        raise AuthenticationError()


# --------------------------------------------------
# Internal upstream headers
# --------------------------------------------------

def upstream_headers():

    return {
        "Authorization": f"Bearer {VLLM_API_KEY}",
        "Content-Type": "application/json",
        "Accept-Encoding": "identity"
    }


# --------------------------------------------------
# Liveness endpoint
# --------------------------------------------------

@app.get("/live")
async def live():

    return {"status": "alive"}


# --------------------------------------------------
# Gateway readiness endpoint
# --------------------------------------------------

@app.get("/health")
async def health(request: Request):

    try:
        response = await request.app.state.client.get(
            "/health_generate",
            timeout=10.0
        )

        if response.status_code == 200:
            return {"status": "ready"}

        return JSONResponse(
            status_code=503,
            content={
                "status": "not_ready",
                "upstream_status": response.status_code
            }
        )

    except httpx.RequestError:

        return JSONResponse(
            status_code=503,
            content={
                "status": "not_ready",
                "reason": "upstream_unavailable"
            }
        )


# --------------------------------------------------
# Chat interface
# --------------------------------------------------

@app.get("/")
async def index():

    return FileResponse(
        STATIC_DIR / "index.html"
    )


# --------------------------------------------------
# Models endpoint
# --------------------------------------------------

@app.get("/v1/models")
async def models(request: Request):

    verify_client_key(request)

    try:

        response = await request.app.state.client.get(
            "/v1/models",
            headers=upstream_headers()
        )

        return Response(
            content=response.content,
            status_code=response.status_code,
            media_type=response.headers.get(
                "content-type",
                "application/json"
            )
        )

    except httpx.RequestError:

        return error_response(
            502,
            "Inference backend unavailable.",
            "server_error",
            "upstream_unavailable"
        )


# --------------------------------------------------
# Chat completions
# --------------------------------------------------

@app.post("/v1/chat/completions")
async def chat_completions(request: Request):

    verify_client_key(request)

    body = await request.body()

    try:
        payload = json.loads(body)

        if not isinstance(payload, dict):
            raise ValueError("Expected JSON object")

        stream = payload.get("stream", False)

        if not isinstance(stream, bool):
            raise ValueError("stream must be a boolean")

    except (ValueError, json.JSONDecodeError):

        return error_response(
            400,
            "Invalid chat completion request.",
            "invalid_request_error",
            "invalid_request"
        )

    client = request.app.state.client

    try:

        upstream_request = client.build_request(
            "POST",
            "/v1/chat/completions",
            content=body,
            headers=upstream_headers()
        )

        upstream_response = await client.send(
            upstream_request,
            stream=stream
        )

        # If upstream returns an error, preserve its body.
        if upstream_response.status_code >= 400:

            content = await upstream_response.aread()

            return Response(
                content=content,
                status_code=upstream_response.status_code,
                media_type=upstream_response.headers.get(
                    "content-type",
                    "application/json"
                )
            )

        # Streaming response
        if stream:

            async def generate():

                try:

                    async for chunk in upstream_response.aiter_raw():
                        yield chunk

                finally:

                    await upstream_response.aclose()

            return StreamingResponse(
                generate(),
                status_code=upstream_response.status_code,
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no"
                }
            )

        # Non-streaming response
        content = await upstream_response.aread()

        return Response(
            content=content,
            status_code=upstream_response.status_code,
            media_type=upstream_response.headers.get(
                "content-type",
                "application/json"
            )
        )

    except httpx.RequestError:

        return error_response(
            502,
            "Unable to communicate with inference backend.",
            "server_error",
            "upstream_unavailable"
        )
