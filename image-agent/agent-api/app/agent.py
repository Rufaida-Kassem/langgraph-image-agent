"""LangGraph image-generation agent. No web-framework code lives here."""
import json
import os
import random
import re
import threading
import uuid
from pathlib import Path
from typing import Annotated, TypedDict

from google import genai
from google.genai import types
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from PIL import Image

# ----------------------------------------------------------------- config (env)
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash")
IMAGE_MODEL_ID = os.getenv("IMAGE_MODEL_ID", "stabilityai/sdxl-turbo")   # or stabilityai/sd-turbo
STEPS = int(os.getenv("STEPS", "2"))
SIZE = int(os.getenv("SIZE", "512"))
SEED = os.getenv("SEED", "42")                  # an integer, or "random"
MAX_QUESTIONS = int(os.getenv("MAX_QUESTIONS", "6"))
MOCK_IMAGES = os.getenv("MOCK_IMAGES", "0") == "1"   # placeholder images, no GPU/model needed
IMAGE_DIR = Path(os.getenv("IMAGE_DIR", "/data/images"))

# ----------------------------------------------------------------- LLM
_client = None

def _get_client():
    global _client
    if _client is None:
        _client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    return _client

def llm(system: str, prompt: str) -> str:
    """The ONLY function that talks to a language model."""
    r = _get_client().models.generate_content(
        model=LLM_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=800,
            response_mime_type="application/json",
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
    )
    return r.text

def parse_json(raw: str) -> dict:
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    return json.loads(raw[raw.find("{"): raw.rfind("}") + 1])

# ----------------------------------------------------------------- image model
_pipe = None
_device = "mock" if MOCK_IMAGES else "unloaded"
_gpu_lock = threading.Lock()     # a diffusion pipeline is not thread-safe

def load_pipeline():
    """Load the diffusion model once, at process start."""
    global _pipe, _device
    if MOCK_IMAGES or _pipe is not None:
        return
    import torch
    from diffusers import AutoPipelineForText2Image

    cuda = torch.cuda.is_available()
    _device = "cuda" if cuda else "cpu"
    _pipe = AutoPipelineForText2Image.from_pretrained(
        IMAGE_MODEL_ID,
        torch_dtype=torch.float16 if cuda else torch.float32,
        variant="fp16" if cuda else None,
    ).to(_device)
    _pipe.set_progress_bar_config(disable=True)

def pipeline_info() -> dict:
    return {"model_loaded": MOCK_IMAGES or _pipe is not None, "device": _device, "model": IMAGE_MODEL_ID}

# ----------------------------------------------------------------- graph
class ImageBotState(TypedDict):
    messages: Annotated[list, add_messages]
    slots: dict
    turns: int
    ready: bool
    prompt: str
    image_path: str
    seed: int

SYSTEM = """You manage the conversation for an image-generation assistant.
Collect these slots: subject (what is in the image), style (e.g. watercolor, photo, anime),
setting (background/place), mood (colors, lighting, feeling).

Each turn you get the current slots, how many questions were already asked, whether an image
was already generated, and the conversation.
1. Update the slots using everything the user said. One answer may fill several slots.
   Only fill a slot from what the user actually said or clearly implied; never invent values,
   unless the user says "surprise me" for that slot.
2. Answers like "idk" or "anything" are not usable: leave that slot empty.
3. ready = true when the subject is concrete AND at least two other slots are filled,
   OR the user asked to generate now and a subject exists.
4. If not ready, write ONE short, friendly next_question about the most valuable missing slot.
   Never repeat a question that was answered. If the last answer was unusable, re-ask more
   concretely with two or three examples.
5. If ready, write image_prompt: one comma-separated Stable Diffusion prompt, under 50 words.
6. If an image was ALREADY generated, the user's message is feedback on it:
   - a tweak ("darker", "make it anime", "add a moon"): change only the affected slots,
     set ready = true and write the new image_prompt from ALL slots;
   - a completely new idea ("something else", "new image"): set reset = true and fill the slots
     only from the new request, then continue from step 3;
   - not a change request (thanks, ok, a question): ready = false, and put a short friendly
     reply in next_question that invites further changes.

Respond with ONLY a JSON object:
{"slots": {"subject": str|null, "style": str|null, "setting": str|null, "mood": str|null},
 "ready": bool, "reset": bool, "next_question": str, "image_prompt": str}"""

def get_role(m):
    if isinstance(m, dict):
        return m.get("role", "")
    return {"human": "user", "ai": "assistant"}.get(getattr(m, "type", ""), "")

def get_content(m):
    return m.get("content", "") if isinstance(m, dict) else getattr(m, "content", str(m))

def assess_node(state: ImageBotState):
    slots = state.get("slots") or {}
    turns = state.get("turns", 0)
    transcript = "\n".join(f"{get_role(m)}: {get_content(m)}" for m in state["messages"]) or "(empty)"
    made = bool(state.get("image_path"))

    try:
        data = parse_json(llm(SYSTEM,
            f"Current slots: {json.dumps(slots)}\nQuestions asked so far: {turns}\n"
            f"Image already generated: {made}" + (f" (last prompt: {state.get('prompt')})" if made else "") +
            f"\nConversation:\n{transcript}"))
    except Exception as e:
        print(f"[assess] LLM/parse problem, asking a generic question: {e}")
        data = {}

    reset = bool(data.get("reset"))
    base = {} if reset else slots
    slots = {**base, **{k: v for k, v in (data.get("slots") or {}).items() if v}}
    if reset:
        turns = 0
    ready = bool(data.get("ready")) or turns >= MAX_QUESTIONS

    if ready:
        prompt = data.get("image_prompt") or ", ".join(slots.values()) or "a beautiful landscape"
        return {"slots": slots, "ready": True, "prompt": prompt,
                "messages": [{"role": "assistant", "content": "Great, I have what I need. Generating your image..."}]}

    question = data.get("next_question") or "Could you tell me more about what you'd like to see?"
    return {"slots": slots, "ready": False, "turns": turns + 1,
            "messages": [{"role": "assistant", "content": question}]}


def ask_user_node(state: ImageBotState):
    answer = interrupt(get_content(state["messages"][-1]))   # graph pauses here
    return {"messages": [{"role": "user", "content": answer}]}

def generate_image_node(state: ImageBotState):
    prompt = state["prompt"]
    seed = random.randint(0, 2**32 - 1) if SEED == "random" else int(SEED)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    path = IMAGE_DIR / f"{uuid.uuid4().hex}.png"

    if MOCK_IMAGES:
        Image.new("RGB", (SIZE, SIZE), color=(seed % 256, 109, 137)).save(path)
    else:
        import torch
        generator = torch.Generator(device="cpu").manual_seed(seed)
        with _gpu_lock:
            image = _pipe(prompt, num_inference_steps=STEPS, guidance_scale=0.0,
                          height=SIZE, width=SIZE, generator=generator).images[0]
        image.save(path)

    return {"image_path": str(path), "prompt": prompt, "seed": seed, "turns": 0, "ready": False,
            "messages": [{"role": "assistant",
                          "content": "Here is your image! Want any changes? "
                                     "Tell me what to tweak, or say 'new image' to start over."}]}

def route(state: ImageBotState):
    return "generate" if state.get("ready") else "ask_user"

_checkpointer = MemorySaver()
_builder = StateGraph(ImageBotState)
_builder.add_node("assess", assess_node)
_builder.add_node("ask_user", ask_user_node)
_builder.add_node("generate", generate_image_node)
_builder.add_edge(START, "assess")
_builder.add_conditional_edges("assess", route, {"ask_user": "ask_user", "generate": "generate"})
_builder.add_edge("ask_user", "assess")
_builder.add_edge("generate", "ask_user")      # stay open for tweaks
graph = _builder.compile(checkpointer=_checkpointer)

# ----------------------------------------------------------------- public API used by FastAPI
INITIAL = {"messages": [], "slots": {}, "turns": 0, "ready": False, "prompt": "", "image_path": "", "seed": 0}

class SessionBroken(Exception):
    """The conversation is not waiting for user input (e.g. an earlier step crashed)."""

def _cfg(thread_id):
    return {"configurable": {"thread_id": thread_id}}

def _image_info(prompt, image_path, seed):
    return {"filename": Path(image_path).name, "prompt": prompt, "seed": seed}

def _run(graph_input, thread_id):
    messages, image = [], None
    for update in graph.stream(graph_input, _cfg(thread_id), stream_mode="updates"):
        for node, out in update.items():
            if node == "__interrupt__" or not isinstance(out, dict):
                continue
            for m in out.get("messages", []):
                if get_role(m) != "user":
                    messages.append({"role": "assistant", "content": get_content(m)})
            if out.get("image_path"):
                image = _image_info(out.get("prompt", ""), out["image_path"], out.get("seed", 0))
    return {"messages": messages, "image": image}

def start(thread_id: str) -> dict:
    return _run(INITIAL, thread_id)

def send(thread_id: str, text: str) -> dict:
    if graph.get_state(_cfg(thread_id)).next != ("ask_user",):
        raise SessionBroken()
    return _run(Command(resume=text), thread_id)

def history(thread_id: str):
    snap = graph.get_state(_cfg(thread_id))
    if not snap.values:
        return None
    msgs = [{"role": get_role(m), "content": get_content(m)} for m in snap.values.get("messages", [])]
    v = snap.values
    image = _image_info(v.get("prompt", ""), v["image_path"], v.get("seed", 0)) if v.get("image_path") else None
    return {"messages": msgs, "image": image}

def delete(thread_id: str):
    if hasattr(_checkpointer, "delete_thread"):
        _checkpointer.delete_thread(thread_id)
