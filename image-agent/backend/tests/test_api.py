from httpx import Response
from fastapi.testclient import TestClient
import pytest

from app import main


class FakeAgentClient:
    def __init__(self):
        self.calls = []
        self.turn = {
            "session_id": "agent-session",
            "messages": [{"role": "assistant", "content": "What should I draw?"}],
            "image": None,
        }

    async def request(self, method, path, **kwargs):
        self.calls.append((method, path, kwargs))
        if method == "POST" and path == "/v1/sessions":
            return Response(201, json=self.turn)
        if method == "POST" and path == "/v1/sessions/agent-session/messages":
            self.turn = {
                "session_id": "agent-session",
                "messages": [{"role": "assistant", "content": "Here is your image!"}],
                "image": {
                    "url": "/v1/images/0123456789abcdef0123456789abcdef.png",
                    "prompt": "A red fox",
                    "seed": 42,
                },
            }
            return Response(200, json=self.turn)
        if method == "GET" and path == "/v1/sessions/agent-session":
            return Response(200, json=self.turn)
        if method == "GET" and path.startswith("/v1/images/"):
            return Response(200, content=b"png-bytes")
        if method == "DELETE" and path == "/v1/sessions/agent-session":
            return Response(204)
        return Response(404, json={"detail": "not found"})

    async def aclose(self):
        pass


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("AGENT_API_KEY", "server-only-key")
    fake = FakeAgentClient()
    def create_client(api_key):
        assert api_key == "server-only-key"
        return fake

    monkeypatch.setattr(main, "create_agent_client", create_client)
    with TestClient(main.app) as client:
        yield client, fake


def test_chat_proxy_hides_agent_session_and_rewrites_image(client):
    web, fake = client
    assert web.get("/").status_code == 200
    started = web.post("/api/chat/sessions")
    assert started.status_code == 201
    web_session_id = started.json()["session_id"]
    assert web_session_id != "agent-session"

    turn = web.post(
        f"/api/chat/sessions/{web_session_id}/messages",
        json={"text": "a red fox"},
    ).json()
    assert turn["image"]["url"] == "/api/chat/images/0123456789abcdef0123456789abcdef.png"
    image = web.get(turn["image"]["url"])
    assert image.content == b"png-bytes"
    assert fake.calls[0][1] == "/v1/sessions"
    assert fake.calls[1][2]["json"] == {"text": "a red fox"}


def test_chat_proxy_restores_history_and_validates_sessions(client):
    web, _ = client
    web_session_id = web.post("/api/chat/sessions").json()["session_id"]

    history = web.get(f"/api/chat/sessions/{web_session_id}")
    assert history.status_code == 200
    assert history.json()["messages"][0]["content"] == "What should I draw?"
    assert web.get("/api/chat/images/../bad.png").status_code in (404, 422)
    assert web.get("/api/chat/sessions/missing").status_code == 404
    assert web.delete(f"/api/chat/sessions/{web_session_id}").status_code == 204
    assert web.get(f"/api/chat/sessions/{web_session_id}").status_code == 404
