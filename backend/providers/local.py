import logging

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .base import BaseProvider

logger = logging.getLogger(__name__)

PRIMARY_MODEL_ID = "Qwen/Qwen2-1.5B-Instruct"
FALLBACK_MODEL_ID = "Qwen/Qwen2-0.5B-Instruct"


class LocalProvider(BaseProvider):
    def __init__(self, model_id: str | None = None, fallback: bool = False):
        if model_id:
            self._model_id = model_id
        elif fallback:
            self._model_id = FALLBACK_MODEL_ID
        else:
            self._model_id = PRIMARY_MODEL_ID

        self._tokenizer = None
        self._model = None

    @property
    def supports_attention(self) -> bool:
        return True

    async def load(self) -> None:
        logger.info("Loading %s …", self._model_id)

        self._tokenizer = AutoTokenizer.from_pretrained(self._model_id)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        self._model = AutoModelForCausalLM.from_pretrained(
            self._model_id,
            device_map="mps",
            dtype=torch.float32,
            attn_implementation="eager",  # required to get attention tensors back
        )
        self._model.eval()

        logger.info(
            "Ready — layers=%d  heads=%d  vocab=%d",
            self._model.config.num_hidden_layers,
            self._model.config.num_attention_heads,
            self._model.config.vocab_size,
        )

    def info(self) -> dict:
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load() first.")
        return {
            "model_name": self._model_id,
            "provider": "local",
            "num_layers": self._model.config.num_hidden_layers,
            "num_heads": self._model.config.num_attention_heads,
            "vocab_size": self._model.config.vocab_size,
            "supports_attention": True,
        }

    async def generate(self, prompt, max_tokens, layer_idx, queue, session_id, attention_cache):
        tokenizer, model = self._tokenizer, self._model
        num_layers = model.config.num_hidden_layers

        input_ids = tokenizer.encode(prompt, return_tensors="pt").to("mps")
        past_key_values = None
        prompt_tokens = tokenizer.convert_ids_to_tokens(input_ids[0].tolist())

        if session_id not in attention_cache:
            attention_cache[session_id] = {}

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

            if token_id in eos_ids:
                break

            # Collect all layers in one CPU transfer per step.
            # Index -1 = last query position — correct for both the full-prompt step (0)
            # and subsequent single-token steps.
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
