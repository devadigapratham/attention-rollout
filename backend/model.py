import os
import asyncio
import logging
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

logger = logging.getLogger(__name__)

# ~3GB download, no token required, 28 layers — rich attention patterns
PRIMARY_MODEL_ID = "Qwen/Qwen2-1.5B-Instruct"
# ~1GB download, swap in with FALLBACK=1
FALLBACK_MODEL_ID = "Qwen/Qwen2-0.5B-Instruct"

_tokenizer = None
_model = None
_model_id = None


def _pick_model_id():
    if os.environ.get("FALLBACK", "0") == "1":
        logger.info("FALLBACK=1 — using %s", FALLBACK_MODEL_ID)
        return FALLBACK_MODEL_ID
    return PRIMARY_MODEL_ID


def load_model(model_id=None):
    global _tokenizer, _model, _model_id

    if _model is not None:
        return _tokenizer, _model

    if model_id is None:
        model_id = _pick_model_id()

    logger.info("Loading %s …", model_id)

    _tokenizer = AutoTokenizer.from_pretrained(model_id)
    if _tokenizer.pad_token is None:
        _tokenizer.pad_token = _tokenizer.eos_token

    _model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="mps",
        dtype=torch.float32,
        attn_implementation="eager",  # required to get attention tensors back
    )
    _model.eval()
    _model_id = model_id

    logger.info(
        "Ready — layers=%d  heads=%d  vocab=%d",
        _model.config.num_hidden_layers,
        _model.config.num_attention_heads,
        _model.config.vocab_size,
    )
    return _tokenizer, _model


def get_model():
    if _model is None:
        raise RuntimeError("Model not loaded. Call load_model() first.")
    return _tokenizer, _model


def model_info():
    _, model = get_model()
    return {
        "model_name": _model_id,
        "num_layers": model.config.num_hidden_layers,
        "num_heads": model.config.num_attention_heads,
        "vocab_size": model.config.vocab_size,
    }


async def generate_with_attention(prompt, max_tokens, layer_idx, queue, session_id, attention_cache):
    tokenizer, model = get_model()
    num_layers = model.config.num_hidden_layers

    input_ids = tokenizer.encode(prompt, return_tensors="pt").to("mps")
    past_key_values = None
    prompt_tokens = tokenizer.convert_ids_to_tokens(input_ids[0].tolist())

    if session_id not in attention_cache:
        attention_cache[session_id] = {}

    # Qwen2 (and other instruct models) can have multiple EOS token IDs
    eos_ids = tokenizer.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = {eos_ids}
    else:
        eos_ids = set(eos_ids or [])

    for step in range(max_tokens):
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids if step == 0 else next_token,
                past_key_values=past_key_values,
                output_attentions=True,
                use_cache=True,
            )

        past_key_values = outputs.past_key_values
        next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
        token_id = int(next_token[0][0])

        # Stop before emitting EOS so special tokens never appear in the stream
        if token_id in eos_ids:
            break

        # Collect all layers in one CPU transfer per step.
        # Use -1 (last query position) — correct at step 0 where full prompt is
        # processed (shape: 1, heads, prompt_len, prompt_len) and at step 1+
        # where only one token is processed (shape: 1, heads, 1, seq_len).
        avg_by_layer = {}
        per_head_by_layer = {}
        for l in range(num_layers):
            attn = outputs.attentions[l]
            avg_by_layer[l] = attn[0, :, -1, :].mean(dim=0).cpu().float().numpy().tolist()
            per_head_by_layer[l] = attn[0, :, -1, :].cpu().float().numpy().tolist()

        attention_cache[session_id][step] = {"avg": avg_by_layer, "per_head": per_head_by_layer}

        await queue.put({
            "token": tokenizer.decode(next_token[0]),
            "token_id": token_id,
            "step": step,
            "prompt_tokens": prompt_tokens if step == 0 else None,
            "attention_avg": avg_by_layer[layer_idx],
            "attention_per_head": per_head_by_layer[layer_idx],
            "layer": layer_idx,
            "total_layers": num_layers,
        })

    await queue.put({"done": True})
