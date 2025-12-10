# services/callbacks.py
from typing import Any, Dict, List
from queue import Queue
import time
import inspect
import asyncio


# ============================================================
# BASE: Supports both async and sync methods
# ============================================================
class PipelineCallback:
    """
    Universal callback base.
    Supports async and sync callback functions.
    """

    async def on_stage_start(self, stage: str, payload: Dict[str, Any]) -> None:
        pass

    async def on_stage_end(self, stage: str, payload: Dict[str, Any]) -> None:
        pass

    async def on_progress(self, value: float) -> None:
        pass

    async def on_log(self, message: str) -> None:
        pass

    async def on_retrieval(self, results: List[dict]) -> None:
        pass

    async def on_llm_stream(self, token: str) -> None:
        pass

    # ------------- SYNC WRAPPERS -------------
    def sync_on_stage_start(self, stage, payload):
        return run_callback(self.on_stage_start(stage, payload))

    def sync_on_stage_end(self, stage, payload):
        return run_callback(self.on_stage_end(stage, payload))

    def sync_on_progress(self, value):
        return run_callback(self.on_progress(value))

    def sync_on_log(self, message):
        return run_callback(self.on_log(message))

    def sync_on_retrieval(self, results):
        return run_callback(self.on_retrieval(results))

    def sync_on_llm_stream(self, token):
        return run_callback(self.on_llm_stream(token))


# ============================================================
# Helper: Run async callback in sync context
# ============================================================
def run_callback(coro):
    """Runs async coroutine safely inside sync Flask thread."""
    if inspect.iscoroutine(coro):
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        if loop.is_running():
            # Running inside an existing loop (e.g., Jupyter)
            return asyncio.create_task(coro)
        else:
            return loop.run_until_complete(coro)
    return coro


# ============================================================
# CONSOLE CALLBACK (sync+async compatible)
# ============================================================
class ConsoleCallback(PipelineCallback):
    async def on_stage_start(self, stage, payload):
        print(f"[Callback] STAGE START: {stage} → {payload}")

    async def on_stage_end(self, stage, payload):
        print(f"[Callback] STAGE END:   {stage} → {payload}")

    async def on_progress(self, value):
        print(f"[Callback] PROGRESS: {value:.1f}%")

    async def on_log(self, message):
        print(f"[Callback] LOG: {message}")

    async def on_retrieval(self, results):
        print(f"[Callback] RETRIEVAL: {len(results)} results")

    async def on_llm_stream(self, token):
        print(f"[Callback] LLM TOKEN: {token}")


# ============================================================
# QUEUE CALLBACK FOR SSE (sync-friendly)
# ============================================================
class QueueCallback(PipelineCallback):
    """
    Pushes all events into a queue for the Flask SSE endpoint.
    """

    def __init__(self, queue: Queue):
        self.queue = queue

    def _push(self, event: Dict[str, Any]):
        event["timestamp"] = time.time()
        self.queue.put(event)

    async def on_stage_start(self, stage, payload):
        self._push({"type": "stage_start", "stage": stage, "data": payload})

    async def on_stage_end(self, stage, payload):
        self._push({"type": "stage_end", "stage": stage, "data": payload})

    async def on_progress(self, value):
        self._push({"type": "progress", "percent": float(value)})

    async def on_log(self, message):
        self._push({"type": "log", "message": message})

    async def on_retrieval(self, results):
        self._push({"type": "retrieval", "count": len(results), "results": results})
