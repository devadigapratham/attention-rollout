from typing import Any

attention_cache: dict[str, dict[int, dict[str, Any]]] = {}


def init_session(session_id: str):
    attention_cache[session_id] = {}


def get_step(session_id: str, step: int):
    return attention_cache.get(session_id, {}).get(step)


def layer_data_for_step(session_id: str, step: int):
    entry = get_step(session_id, step)
    return entry.get("avg") if entry else None


def prune_old_sessions(max_sessions=10):
    if len(attention_cache) > max_sessions:
        del attention_cache[next(iter(attention_cache))]
