import logging

import anthropic

from .base import BaseProvider

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-3-5-haiku-20241022"


class AnthropicProvider(BaseProvider):

    def __init__(self, api_key: str, model_id: str | None):
        self._api_key = api_key
        self._model_id = model_id or DEFAULT_MODEL
        self._client: anthropic.AsyncAnthropic | None = None

    async def load(self) -> None:
        self._client = anthropic.AsyncAnthropic(api_key=self._api_key)
        logger.info("Provider ready — anthropic · %s", self._model_id)

    def info(self) -> dict:
        return {
            "model_name": self._model_id,
            "provider": "anthropic",
            "num_layers": None,
            "num_heads": None,
            "vocab_size": None,
            "supports_attention": False,
        }

    async def generate(self, prompt, max_tokens, layer_idx, queue, session_id, attention_cache):
        step = 0
        try:
            async with self._client.messages.stream(
                model=self._model_id,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            ) as stream:
                async for text in stream.text_stream:
                    if text:
                        await queue.put({
                            "token": text,
                            "token_id": None,
                            "step": step,
                            "prompt_tokens": None,
                            "attention_avg": None,
                            "attention_per_head": None,
                            "layer": None,
                            "total_layers": 0,
                        })
                        step += 1
        except Exception as exc:
            logger.error("Anthropic stream error: %s", exc)
        finally:
            await queue.put({"done": True})
