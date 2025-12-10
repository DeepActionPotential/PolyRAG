# services/flask_sse.py
import json
import uuid
import time
from typing import Any, Dict, List, Optional
from queue import Queue
import asyncio

from services.callbacks import PipelineCallback

# Create a global queue that will hold SSE events
# (module-level so app.py can import it)
EVENT_QUEUE: "Queue[Dict[str, Any]]" = Queue()


def _make_event(event_type: str, payload: Dict[str, Any], job_id: Optional[str] = None) -> Dict:
    """
    Standard event envelope put into the queue.
    """
    ev = {
        "id": str(uuid.uuid4()),
        "ts": time.time(),
        "type": event_type,
        "job_id": job_id,
        "payload": payload,
    }
    return ev


class SSECallback(PipelineCallback):
    """
    Callback that emits pipeline events to a central queue for SSE streaming.
    All callback methods are async (to match PipelineCallback).
    """

    def __init__(self, queue: Optional[Queue] = None, job_id: Optional[str] = None):
        self.q = queue or EVENT_QUEUE
        self.job_id = job_id

    async def on_stage_start(self, stage: str, payload: Dict[str, Any]) -> None:
        ev = _make_event("stage_start", {"stage": stage, **(payload or {})}, job_id=self.job_id)
        self.q.put(ev)

    async def on_stage_end(self, stage: str, payload: Dict[str, Any]) -> None:
        ev = _make_event("stage_end", {"stage": stage, **(payload or {})}, job_id=self.job_id)
        self.q.put(ev)

    async def on_progress(self, value: float) -> None:
        ev = _make_event("progress", {"progress": float(value)}, job_id=self.job_id)
        self.q.put(ev)

    async def on_log(self, message: str) -> None:
        ev = _make_event("log", {"message": str(message)}, job_id=self.job_id)
        self.q.put(ev)

    async def on_retrieval(self, results: List[dict]) -> None:
        ev = _make_event("retrieval", {"results": results}, job_id=self.job_id)
        self.q.put(ev)

    async def on_llm_stream(self, token: str) -> None:
        ev = _make_event("llm_token", {"token": token}, job_id=self.job_id)
        self.q.put(ev)
