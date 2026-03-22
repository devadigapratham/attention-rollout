import asyncio
import json
import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from cache import attention_cache, init_session, layer_data_for_step, prune_old_sessions
from model import generate_with_attention, load_model, model_info

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s")
logger = logging.getLogger(__name__)

_model_loaded = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model_loaded
    try:
        load_model()
        _model_loaded = True
    except Exception as exc:
        logger.error("Model load failed: %s", exc)
    yield


app = FastAPI(title="Attention Rollout Live", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = Field(default=80, ge=1, le=512)
    layer: int = Field(default=-1)
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": _model_loaded, "device": "mps"}


@app.get("/model_info")
async def get_model_info():
    if not _model_loaded:
        raise HTTPException(503, "Model not loaded yet")
    return model_info()


@app.get("/layers")
async def get_layers(session_id: str = Query(...), step: int = Query(...)):
    data = layer_data_for_step(session_id, step)
    if data is None:
        raise HTTPException(404, f"No cached data for session={session_id} step={step}")
    return {"session_id": session_id, "step": step, "layers": {str(k): v for k, v in data.items()}}


@app.post("/generate")
async def generate(req: GenerateRequest):
    if not _model_loaded:
        raise HTTPException(503, "Model not loaded yet")

    info = model_info()
    num_layers = info["num_layers"]
    layer_idx = req.layer if req.layer >= 0 else num_layers // 2
    layer_idx = max(0, min(layer_idx, num_layers - 1))

    init_session(req.session_id)
    prune_old_sessions()

    queue: asyncio.Queue = asyncio.Queue()

    asyncio.ensure_future(
        generate_with_attention(
            prompt=req.prompt,
            max_tokens=req.max_tokens,
            layer_idx=layer_idx,
            queue=queue,
            session_id=req.session_id,
            attention_cache=attention_cache,
        )
    )

    async def event_generator():
        while True:
            event = await queue.get()
            if event.get("done"):
                yield {"event": "done", "data": json.dumps({"done": True})}
                break
            yield {"event": "token", "data": json.dumps(event)}

    return EventSourceResponse(event_generator())
