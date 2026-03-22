import os

# Which backend to use: local | openai | openrouter | anthropic | custom
PROVIDER = os.getenv("PROVIDER", "local").lower()

# Model to use — each provider has its own default if unset
MODEL_ID = os.getenv("MODEL_ID", None)

# Legacy flag: FALLBACK=1 still works for local provider
FALLBACK = os.getenv("FALLBACK", "0") == "1"

# API keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

# Override base URL for any OpenAI-compatible endpoint (Ollama, LM Studio, etc.)
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "")
