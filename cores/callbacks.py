# services/callbacks.py
from typing import Any, Dict, List
import time
import inspect
import asyncio


# ============================================================
# Helper: Run async callback safely inside sync context
# ============================================================
def run_callback(coro):
    """Runs async coroutine safely inside sync Flask worker threads."""
    if inspect.iscoroutine(coro):
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        if loop.is_running():
            # Running inside an existing loop → schedule
            return asyncio.create_task(coro)
        else:
            # Normal Flask thread → run sync
            return loop.run_until_complete(coro)

    return coro


# ============================================================
# BASE CALLBACK CLASS: Async + Sync Compatible
# ============================================================
class PipelineCallback:
    """
    Unified callback foundation.
    Supports async callbacks (InputManager)
    AND sync callbacks (PipelineManager).
    """

    # -------- ASYNC INTERFACE --------
    async def on_stage_start(self, stage: str, payload: Dict[str, Any]):
        pass

    async def on_stage_end(self, stage: str, payload: Dict[str, Any]):
        pass

    async def on_progress(self, value: float):
        pass

    async def on_log(self, message: str):
        pass

    async def on_retrieval(self, results: List[dict]):
        pass

    async def on_llm_stream(self, token: str):
        pass

    # -------- SYNC WRAPPERS FOR PIPELINEMANAGER --------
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
# CONSOLE CALLBACK  (debug prints)
# ============================================================
class ConsoleCallback(PipelineCallback):

    async def on_stage_start(self, stage, payload):
        print(f"[Callback] STAGE START: {stage} → {payload}")

    async def on_stage_end(self, stage, payload):
        print(f"[Callback] STAGE END:   {stage} → {payload}")

    async def on_progress(self, value):
        print(f"[Callback] PROGRESS: {float(value):.1f}%")

    async def on_log(self, message):
        print(f"[Callback] LOG: {message}")

    async def on_retrieval(self, results):
        print(f"[Callback] RETRIEVAL: {len(results)} results")

    async def on_llm_stream(self, token):
        print(f"[Callback] LLM TOKEN: {token}")
