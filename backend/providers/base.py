import asyncio
from abc import ABC, abstractmethod


class BaseProvider(ABC):

    @property
    def supports_attention(self) -> bool:
        return False

    @abstractmethod
    async def load(self) -> None: ...

    @abstractmethod
    def info(self) -> dict: ...

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        max_tokens: int,
        layer_idx: int,
        queue: asyncio.Queue,
        session_id: str,
        attention_cache: dict,
    ) -> None: ...
