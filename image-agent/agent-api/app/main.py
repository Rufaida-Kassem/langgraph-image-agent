"""HTTP API around the agent. Run with ONE worker: sessions live in this process's memory."""
import logging
import os
import re
import secrets
import threading
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app import agent

log = logging.getLogger("agent-api")
API_KEY = os.getenv("AGENT_API_KEY", "")
SESSION_TTL = int(os.getenv("SESSION_TTL_MIN", "60")) * 60       # idle sessions are dropped
IMAGE_TTL = int(os.getenv("IMAGE_TTL_MIN", "120")) * 60          # old image files are deleted
MAX_USER_TURNS = int(os.getenv("MAX_USER_TURNS", "30"))          # messages per session
MAX_SESSIONS = int(os.getenv("MAX_SESSIONS", "200"))

class Session:
    def __init__(self):
        self.lock = threading.Lock()
        self.last_used = time.time()
        self.turns = 0

_sessions: dict[str, Session] = {}
_registry = threading.Lock()

@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("GOOGLE_API_KEY is not set")
    if not API_KEY:
        log.warning("AGENT_API_KEY is empty: the API is open to anyone who can reach it!")
    agent.IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    agent.load_pipeline()                    # fail fast if the model cannot load
    yield

app = FastAPI(title="Image Agent API", version="1.0", lifespan=lifespan)

def require_key(x_api_key: str = Header(default="")):
    if API_KEY and not secrets.compare_digest(x_api_key.encode(), API_KEY.encode()):
        raise HTTPException(401, "invalid or missing X-API-Key")

# ------------------------------------------------------------------ schemas
class Msg(BaseModel):
    role: str
    content: str

class ImageInfo(BaseModel):
    url: str
    prompt: str
    seed: int

class TurnOut(BaseModel):
    session_id: str
    messages: list[Msg]
    image: ImageInfo | None = None

class MessageIn(BaseModel):
    text: str = Field(min_length=1, max_length=1000)

def _image(info):
    if not info:
        return None
    return ImageInfo(url=f"/v1/images/{info['filename']}", prompt=info["prompt"], seed=info["seed"])

# ------------------------------------------------------------------ housekeeping
def _sweep():
    now = time.time()
    with _registry:
        for sid in [k for k, s in _sessions.items() if now - s.last_used > SESSION_TTL and not s.lock.locked()]:
            _sessions.pop(sid, None)
            agent.delete(sid)
    if agent.IMAGE_DIR.is_dir():
        for f in agent.IMAGE_DIR.glob("*.png"):
            try:
                if now - f.stat().st_mtime > IMAGE_TTL:
                    f.unlink()
            except OSError:
                pass

def _get(session_id: str) -> Session:
    with _registry:
        s = _sessions.get(session_id)
    if not s:
        raise HTTPException(404, "unknown or expired session")
    return s

# ------------------------------------------------------------------ routes
@app.get("/health")
def health():
    info = agent.pipeline_info()
    return {"status": "ok" if info["model_loaded"] else "loading", **info, "sessions": len(_sessions)}

@app.post("/v1/sessions", response_model=TurnOut, status_code=201, dependencies=[Depends(require_key)])
def create_session():
    _sweep()
    with _registry:
        if len(_sessions) >= MAX_SESSIONS:
            raise HTTPException(429, "too many active sessions, try again later")
        sid = uuid.uuid4().hex
        _sessions[sid] = Session()
    try:
        out = agent.start(sid)
    except Exception:
        log.exception("start failed")
        with _registry:
            _sessions.pop(sid, None)
        raise HTTPException(502, "agent error")
    return TurnOut(session_id=sid, messages=out["messages"], image=_image(out["image"]))

@app.post("/v1/sessions/{session_id}/messages", response_model=TurnOut, dependencies=[Depends(require_key)])
def send_message(session_id: str, body: MessageIn):
    s = _get(session_id)
    if not s.lock.acquire(blocking=False):
        raise HTTPException(409, "this session is still processing the previous message")
    try:
        if s.turns >= MAX_USER_TURNS:
            raise HTTPException(429, "message limit reached for this session")
        s.turns += 1
        s.last_used = time.time()
        out = agent.send(session_id, body.text.strip())
    except agent.SessionBroken:
        raise HTTPException(409, "session is not waiting for input; create a new session")
    except HTTPException:
        raise
    except Exception:
        log.exception("agent error")
        raise HTTPException(502, "agent error")
    finally:
        s.lock.release()
    return TurnOut(session_id=session_id, messages=out["messages"], image=_image(out["image"]))

@app.get("/v1/sessions/{session_id}", response_model=TurnOut, dependencies=[Depends(require_key)])
def get_session(session_id: str):
    _get(session_id)
    h = agent.history(session_id)
    if h is None:
        raise HTTPException(404, "unknown or expired session")
    return TurnOut(session_id=session_id, messages=h["messages"], image=_image(h["image"]))

@app.delete("/v1/sessions/{session_id}", status_code=204, dependencies=[Depends(require_key)])
def delete_session(session_id: str):
    with _registry:
        _sessions.pop(session_id, None)
    agent.delete(session_id)

@app.get("/v1/images/{name}", dependencies=[Depends(require_key)])
def get_image(name: str):
    if not re.fullmatch(r"[0-9a-f]{32}\.png", name):
        raise HTTPException(404, "not found")
    path = agent.IMAGE_DIR / name
    if not path.is_file():
        raise HTTPException(404, "image expired or not found")
    return FileResponse(path, media_type="image/png")
