import config
from .base import BaseProvider


def build_provider() -> BaseProvider:
    p = config.PROVIDER

    if p == "local":
        from .local import LocalProvider
        return LocalProvider(model_id=config.MODEL_ID, fallback=config.FALLBACK)

    if p in ("openai", "openrouter", "custom"):
        from .openai_compat import OpenAICompatProvider
        key = (
            config.OPENROUTER_API_KEY if p == "openrouter" else config.OPENAI_API_KEY
        )
        return OpenAICompatProvider(
            api_key=key,
            model_id=config.MODEL_ID,
            base_url=config.OPENAI_BASE_URL,
            label=p,
        )

    if p == "anthropic":
        from .anthropic import AnthropicProvider
        return AnthropicProvider(api_key=config.ANTHROPIC_API_KEY, model_id=config.MODEL_ID)

    raise ValueError(
        f"Unknown PROVIDER={p!r}. Choose: local | openai | openrouter | anthropic | custom"
    )


__all__ = ["build_provider", "BaseProvider"]
