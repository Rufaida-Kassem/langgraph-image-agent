import logging
import os
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

log = logging.getLogger("image-agent-web")
FRONTEND_FILE = Path(__file__).resolve().parents[2] / "frontend" / "index.html"
IMAGE_NAME = re.compile(r"[0-9a-f]{32}\.png")
sessions: dict[str, str] = {}


def create_agent_client(api_key: str) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url=os.getenv("AGENT_API_URL", "http://agent-api:8000"),
        headers={"X-API-Key": api_key},
        timeout=120,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    api_key = os.getenv("AGENT_API_KEY", "")
    if not api_key:
        raise RuntimeError("AGENT_API_KEY is not set")
    app.state.agent_client = create_agent_client(api_key)
    try:
        yield
    finally:
        await app.state.agent_client.aclose()


app = FastAPI(title="Image Chat", lifespan=lifespan)


class MessageIn(BaseModel):
    text: str = Field(min_length=1, max_length=1000)


async def agent_request(method: str, path: str, **kwargs) -> httpx.Response:
    try:
        response = await app.state.agent_client.request(method, path, **kwargs)
    except httpx.RequestError as exc:
        log.warning("Agent API request failed: %s", exc)
        raise HTTPException(502, "Image agent is unavailable") from exc

    if response.is_error:
        status = response.status_code if response.status_code < 500 else 502
        raise HTTPException(status, f"Image agent request failed ({response.status_code})")
    return response


def agent_session_id(web_session_id: str) -> str:
    session_id = sessions.get(web_session_id)
    if session_id is None:
        raise HTTPException(404, "unknown or expired session")
    return session_id


def public_turn(data: dict, web_session_id: str) -> dict:
    image = data.get("image")
    if image:
        filename = image["url"].rsplit("/", 1)[-1]
        if not IMAGE_NAME.fullmatch(filename):
            raise HTTPException(502, "Image agent returned an invalid image URL")
        image["url"] = f"/api/chat/images/{filename}"
    data["session_id"] = web_session_id
    return data


@app.get("/")
def index():
    return FileResponse(FRONTEND_FILE, media_type="text/html")


@app.post("/api/chat/sessions", status_code=201)
async def create_session():
    response = await agent_request("POST", "/v1/sessions")
    data = response.json()
    web_session_id = uuid.uuid4().hex
    sessions[web_session_id] = data["session_id"]
    return public_turn(data, web_session_id)


@app.get("/api/chat/sessions/{web_session_id}")
async def get_session(web_session_id: str):
    session_id = agent_session_id(web_session_id)
    response = await agent_request("GET", f"/v1/sessions/{session_id}")
    return public_turn(response.json(), web_session_id)


@app.post("/api/chat/sessions/{web_session_id}/messages")
async def send_message(web_session_id: str, body: MessageIn):
    session_id = agent_session_id(web_session_id)
    response = await agent_request(
        "POST",
        f"/v1/sessions/{session_id}/messages",
        json={"text": body.text},
    )
    return public_turn(response.json(), web_session_id)


@app.delete("/api/chat/sessions/{web_session_id}", status_code=204)
async def delete_session(web_session_id: str):
    session_id = agent_session_id(web_session_id)
    await agent_request("DELETE", f"/v1/sessions/{session_id}")
    sessions.pop(web_session_id, None)
    return Response(status_code=204)


@app.get("/api/chat/images/{filename}")
async def get_image(filename: str):
    if not IMAGE_NAME.fullmatch(filename):
        raise HTTPException(404, "not found")
    response = await agent_request("GET", f"/v1/images/{filename}")
    return Response(content=response.content, media_type="image/png")
