# services/flask_sse.py
import json
import uuid
import time
from typing import Any, Dict, List, Optional
from queue import Queue

from cores.callbacks import PipelineCallback


# Global event queue (used by app.py /api/events stream)
EVENT_QUEUE: "Queue[Dict[str, Any]]" = Queue()


def _make_event(event_type: str, payload: Dict[str, Any], job_id: Optional[str]):
    return {
        "id": str(uuid.uuid4()),
        "ts": time.time(),
        "type": event_type,
        "job_id": job_id,
        "payload": payload,
    }


class SSECallback(PipelineCallback):
    """
    Sends ALL pipeline callback events into EVENT_QUEUE for SSE.
    Works with both async and sync pipeline emitters.
    """

    def __init__(self, job_id: Optional[str] = None, queue: Optional[Queue] = None):
        self.job_id = job_id
        self.q = queue or EVENT_QUEUE

    # --------------------------
    # INTERNAL QUEUE HELPER
    # --------------------------
    def _push(self, event_type: str, payload: Dict[str, Any]):
        ev = _make_event(event_type, payload, self.job_id)
        self.q.put(ev)

    # --------------------------
    # SYNC CALLBACKS (PipelineManager)
    # --------------------------
    def sync_on_stage_start(self, stage, payload):
        self._push("stage_start", {"stage": stage, **(payload or {})})

    def sync_on_stage_end(self, stage, payload):
        self._push("stage_end", {"stage": stage, **(payload or {})})

    def sync_on_progress(self, value):
        self._push("progress", {"progress": float(value)})

    def sync_on_log(self, message):
        self._push("log", {"message": str(message)})

    def sync_on_retrieval(self, results):
        self._push("retrieval", {"results": results})

    def sync_on_llm_stream(self, token):
        self._push("llm_token", {"token": token})

    # --------------------------
    # ASYNC CALLBACKS (InputManager)
    # --------------------------
    async def on_stage_start(self, stage: str, payload: Dict[str, Any]):
        self.sync_on_stage_start(stage, payload)

    async def on_stage_end(self, stage: str, payload: Dict[str, Any]):
        self.sync_on_stage_end(stage, payload)

    async def on_progress(self, value: float):
        self.sync_on_progress(value)

    async def on_log(self, message: str):
        self.sync_on_log(message)

    async def on_retrieval(self, results: List[dict]):
        self.sync_on_retrieval(results)

    async def on_llm_stream(self, token: str):
        self.sync_on_llm_stream(token)
