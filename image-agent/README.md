# Image Agent: API + Docker

```
Frontend  ──HTTP──▶  Backend (your server)  ──HTTP + X-API-Key──▶  agent-api (this repo, GPU container)
(browser)            auth, users, storage                           FastAPI + LangGraph + Gemini + SDXL-Turbo
```

The frontend never talks to the agent directly. Your backend owns user auth, rate limits, and the `X-API-Key`.

## Run it

```bash
cp .env.example .env          # fill in GOOGLE_API_KEY and AGENT_API_KEY
docker compose up --build     # first start downloads the model (several GB); it is cached in the `models` volume
curl localhost:8000/health    # {"status":"ok","model_loaded":true,"device":"cuda",...}
```

Needs an NVIDIA GPU host with the NVIDIA Container Toolkit. To develop your backend/frontend on a laptop
without a GPU, set `MOCK_IMAGES=1` (placeholder images) and delete the `deploy:` block in `docker-compose.yml`.
Interactive docs: http://localhost:8000/docs

## API

All routes except `/health` need the header `X-API-Key: <AGENT_API_KEY>`.

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/sessions` | Start a conversation. Returns `session_id` and the agent's first question. |
| POST | `/v1/sessions/{id}/messages` | Body `{"text": "..."}`. Returns the agent's new messages, plus `image` when one was generated. |
| GET | `/v1/sessions/{id}` | Full history + latest image (to restore the UI after a page reload). |
| DELETE | `/v1/sessions/{id}` | End a session. |
| GET | `/v1/images/{file}` | The PNG (use the `image.url` from a response). |
| GET | `/health` | Liveness + whether the model is loaded. |

```bash
KEY="X-API-Key: change-me"
SID=$(curl -s -X POST localhost:8000/v1/sessions -H "$KEY" | python3 -c "import sys,json; print(json.load(sys.stdin)['session_id'])")
curl -s -X POST localhost:8000/v1/sessions/$SID/messages -H "$KEY" -H "Content-Type: application/json" \
     -d '{"text": "a red fox, watercolor, in a snowy forest"}'
# {"session_id":"...","messages":[{"role":"assistant","content":"Great, I have what I need. Generating your image..."},
#  {"role":"assistant","content":"Here is your image! Want any changes? ..."}],
#  "image":{"url":"/v1/images/<id>.png","prompt":"...","seed":42}}
```

Errors: `401` bad key, `404` unknown/expired session, `409` previous message still processing (or session broken: start a new one),
`422` bad body, `429` session/message limit, `502` the LLM or image model failed.

## Linking the backend (Node/TypeScript example; same idea in any language)

```ts
// agent.client.ts
const BASE = process.env.AGENT_API_URL!;                 // http://agent-api:8000
const H = { "Content-Type": "application/json", "X-API-Key": process.env.AGENT_API_KEY! };

async function call(path: string, init: RequestInit = {}) {
  const r = await fetch(`${BASE}${path}`, { ...init, headers: { ...H, ...init.headers } });
  if (!r.ok) throw Object.assign(new Error(`agent ${r.status}`), { status: r.status });
  return r;
}
export const startSession = async () => (await call("/v1/sessions", { method: "POST" })).json();
export const sendMessage = async (id: string, text: string) =>
  (await call(`/v1/sessions/${id}/messages`, { method: "POST", body: JSON.stringify({ text }) })).json();
export const getImage = async (url: string) => Buffer.from(await (await call(url)).arrayBuffer());
```

Expose your own routes (behind YOUR user auth), for example:
`POST /api/chat/sessions`, `POST /api/chat/sessions/:id/messages`, `GET /api/chat/images/:file`.
Store `session_id` against the logged-in user and check ownership on every call; the id is the only handle to a conversation.
Rewrite `image.url` to your own image route before returning it, so the browser never sees the agent's address or key.

## Frontend (React) calling YOUR backend

```tsx
async function send(sessionId: string, text: string) {
  const r = await fetch(`/api/chat/sessions/${sessionId}/messages`, {
    method: "POST", headers: { "Content-Type": "application/json" }, credentials: "include",
    body: JSON.stringify({ text }),
  });
  if (!r.ok) throw new Error(String(r.status));
  return r.json();            // { messages: [{role, content}], image?: { url, prompt, seed } }
}
// render: messages.map(m => <Bubble role={m.role}>{m.content}</Bubble>)  and  image && <img src={image.url} />
```
A generation takes a few seconds, so show a spinner while the request is pending and disable the input (the agent returns `409` if you send a second message too early).

## Things to know before production

- **One worker, one replica.** Conversations live in the process's RAM (LangGraph `MemorySaver`). Idle sessions are dropped after `SESSION_TTL_MIN`; a restart loses all conversations. To scale out or survive restarts, switch to a persistent checkpointer (Postgres/Redis) first.
- **One GPU job at a time.** Image generation is serialized with a lock; under load requests queue up. Add a limit in your backend.
- **Cost control** belongs in your backend: per-user rate limits, because every message costs a Gemini call and GPU time.
- **Do not publish port 8000** in production, and never put `AGENT_API_KEY` in frontend code.
- **Tests:** `cd agent-api && MOCK_IMAGES=1 pytest -q` (fake LLM, no GPU needed).
