import logging

from openai import AsyncOpenAI

from .base import BaseProvider

logger = logging.getLogger(__name__)

# Default models per label — override with MODEL_ID env var
_DEFAULTS = {
    "openai":     "gpt-4o-mini",
    "openrouter": "openai/gpt-4o-mini",
    "custom":     "gpt-3.5-turbo",
}

_BASE_URLS = {
    "openrouter": "https://openrouter.ai/api/v1",
}


class OpenAICompatProvider(BaseProvider):
    """
    Covers OpenAI, OpenRouter, and any OpenAI-compatible endpoint
    (Ollama, LM Studio, vLLM, etc.) by setting OPENAI_BASE_URL.
    """

    def __init__(self, api_key: str, model_id: str | None, base_url: str, label: str):
        self._api_key = api_key
        self._model_id = model_id or _DEFAULTS.get(label, "gpt-4o-mini")
        self._base_url = base_url or _BASE_URLS.get(label) or None
        self._label = label
        self._client: AsyncOpenAI | None = None

    async def load(self) -> None:
        kwargs: dict = {"api_key": self._api_key}
        if self._base_url:
            kwargs["base_url"] = self._base_url
        self._client = AsyncOpenAI(**kwargs)
        logger.info("Provider ready — %s · %s", self._label, self._model_id)

    def info(self) -> dict:
        return {
            "model_name": self._model_id,
            "provider": self._label,
            "num_layers": None,
            "num_heads": None,
            "vocab_size": None,
            "supports_attention": False,
        }

    async def generate(self, prompt, max_tokens, layer_idx, queue, session_id, attention_cache):
        step = 0
        try:
            stream = await self._client.chat.completions.create(
                model=self._model_id,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                stream=True,
            )
            async for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    await queue.put({
                        "token": delta,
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
            logger.error("%s stream error: %s", self._label, exc)
        finally:
            await queue.put({"done": True})
