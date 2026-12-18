"""Run with:  MOCK_IMAGES=1 pytest -q   (no GPU, no Gemini key needed: the LLM is faked)."""
import json
import os
import tempfile

os.environ.setdefault("MOCK_IMAGES", "1")
os.environ["GOOGLE_API_KEY"] = "test"
os.environ["AGENT_API_KEY"] = "secret"
os.environ["IMAGE_DIR"] = tempfile.mkdtemp()
os.environ["MAX_USER_TURNS"] = "6"

import pytest
from fastapi.testclient import TestClient

from app import agent, main

H = {"X-API-Key": "secret"}

@pytest.fixture()
def client(monkeypatch):
    script = iter([
        {"slots": {}, "ready": False, "next_question": "What should I draw?"},
        {"slots": {"subject": "a red fox", "style": "watercolor", "setting": "snowy forest"},
         "ready": True, "image_prompt": "a red fox, watercolor, snowy forest"},
        {"slots": {"subject": "a red fox", "style": "watercolor", "setting": "snowy forest", "mood": "dark"},
         "ready": True, "image_prompt": "a red fox, watercolor, snowy forest, dark"},
        {"slots": {}, "ready": False, "next_question": "You're welcome! Anything else to change?"},
    ])
    monkeypatch.setattr(agent, "llm", lambda system, prompt: json.dumps(next(script)))
    with TestClient(main.app) as c:
        yield c

def test_auth_and_health(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.post("/v1/sessions").status_code == 401
    assert client.post("/v1/sessions", headers={"X-API-Key": "nope"}).status_code == 401

def test_full_conversation(client):
    r = client.post("/v1/sessions", headers=H)
    assert r.status_code == 201
    sid = r.json()["session_id"]
    assert r.json()["messages"][0]["content"] == "What should I draw?"
    assert r.json()["image"] is None

    r = client.post(f"/v1/sessions/{sid}/messages", headers=H, json={"text": "a red fox, watercolor, snowy forest"})
    body = r.json()
    assert r.status_code == 200 and body["image"]["seed"] == 42
    assert [m["role"] for m in body["messages"]] == ["assistant", "assistant"]   # "generating..." + "here is your image"
    img = client.get(body["image"]["url"], headers=H)
    assert img.status_code == 200 and img.content[:4] == b"\x89PNG"
    assert client.get(body["image"]["url"]).status_code == 401                    # images need the key too

    # follow-up keeps the same session: tweak, then a thank-you (no new image)
    r = client.post(f"/v1/sessions/{sid}/messages", headers=H, json={"text": "make it darker"})
    assert r.json()["image"]["prompt"].endswith("dark")
    r = client.post(f"/v1/sessions/{sid}/messages", headers=H, json={"text": "thanks!"})
    assert r.json()["image"] is None and "welcome" in r.json()["messages"][0]["content"]

    h = client.get(f"/v1/sessions/{sid}", headers=H).json()
    assert len(h["messages"]) == 9 and h["image"]["prompt"].endswith("dark")       # nothing forgotten

    assert client.delete(f"/v1/sessions/{sid}", headers=H).status_code == 204
    assert client.post(f"/v1/sessions/{sid}/messages", headers=H, json={"text": "hi"}).status_code == 404

def test_validation_and_limits(client):
    assert client.post("/v1/sessions/nope/messages", headers=H, json={"text": "hi"}).status_code == 404
    sid = client.post("/v1/sessions", headers=H).json()["session_id"]
    assert client.post(f"/v1/sessions/{sid}/messages", headers=H, json={"text": ""}).status_code == 422
    assert client.post(f"/v1/sessions/{sid}/messages", headers=H, json={"text": "x" * 1001}).status_code == 422
    assert client.get("/v1/images/../../etc/passwd", headers=H).status_code in (404, 422)
    assert client.get("/v1/images/" + "0" * 32 + ".png", headers=H).status_code == 404
