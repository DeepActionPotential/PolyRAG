# app.py
import os
import uuid
import json
import time
import threading
from pathlib import Path
from typing import Dict, Any, Optional, List
from queue import Empty

from flask import (
    Flask, request, jsonify, Response,
    send_from_directory, render_template, stream_with_context
)
from werkzeug.utils import secure_filename

# --- Pipeline + Callbacks ---
from services.pipeline_manager import PipelineManager
from services.flask_sse import SSECallback, EVENT_QUEUE
from services.callbacks import ConsoleCallback   # optional console logging

# --------------------------------------------------------------------
# CONFIGURATION
# --------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.resolve()
UPLOAD_DIR = PROJECT_ROOT / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "mp3", "wav", "m4a", "pdf"}

# --------------------------------------------------------------------
# FLASK SETUP
# --------------------------------------------------------------------
app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 512  # 512 MB

# --------------------------------------------------------------------
# PIPELINE MANAGER (lazy init)
# --------------------------------------------------------------------
_pipeline_manager: Optional[PipelineManager] = None
_pipeline_lock = threading.Lock()


def get_pipeline_manager() -> PipelineManager:
    """
    Lazily create PipelineManager once, thread-safe.
    """
    global _pipeline_manager
    with _pipeline_lock:
        if _pipeline_manager is None:
            _pipeline_manager = PipelineManager(
                faiss_dim=384,
                faiss_index_path=str(PROJECT_ROOT / "rag_index"),
                google_api_key=os.getenv("GOOGLE_API_KEY", None),
                llm_model_name="gemini-2.5-flash-lite",
                callbacks=[]  # callbacks added per-job
            )
        return _pipeline_manager


# --------------------------------------------------------------------
# UTILITIES
# --------------------------------------------------------------------
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# --------------------------------------------------------------------
# FRONTEND ROUTES
# --------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/static/<path:filename>")
def static_files(filename):
    return send_from_directory(app.static_folder, filename)


# --------------------------------------------------------------------
# FILE UPLOAD
# --------------------------------------------------------------------
@app.route("/api/upload", methods=["POST"])
def api_upload():
    """
    Accept multipart file uploads.
    Files saved under: uploads/<job_id>/filename.ext
    """
    files = request.files.getlist("files")
    if not files:
        return jsonify({"error": "No files uploaded"}), 400

    job_id = str(int(time.time()))
    job_dir = UPLOAD_DIR / job_id
    job_dir.mkdir(exist_ok=True)

    saved_files = []
    for f in files:
        if allowed_file(f.filename):
            filename = secure_filename(f.filename)
            fp = job_dir / filename
            f.save(fp)
            saved_files.append(str(fp))

    # Emit a log event
    EVENT_QUEUE.put({
        "id": str(uuid.uuid4()),
        "ts": time.time(),
        "type": "log",
        "job_id": job_id,
        "payload": {"message": f"Uploaded {len(saved_files)} files"}
    })

    return jsonify({"job_id": job_id, "files": saved_files}), 200


# --------------------------------------------------------------------
# BACKGROUND INGEST JOB
# --------------------------------------------------------------------
def _run_ingest_job(text_inputs: List[str], files: List[str], job_id: str):
    pm = get_pipeline_manager()

    # Attach callbacks for this job
    pm.callbacks = [SSECallback(job_id=job_id), ConsoleCallback()]

    try:
        pm.ingest(text_inputs, files)
    except Exception as e:
        EVENT_QUEUE.put({
            "id": str(uuid.uuid4()),
            "ts": time.time(),
            "type": "error",
            "job_id": job_id,
            "payload": {"error": str(e)}
        })


@app.route("/api/ingest", methods=["POST"])
def api_ingest():
    """
    JSON:
    {
        "job_id": "...",
        "text_inputs": [...],
        "files": [...]   # optional (if job_id provided, auto-detect uploaded dir)
    }
    """
    data = request.get_json(silent=True) or {}
    job_id = data.get("job_id") or str(uuid.uuid4())
    text_inputs = data.get("text_inputs", [])
    provided_files = data.get("files", [])

    # Auto-discover uploaded files if job_id used
    if data.get("job_id"):
        job_dir = UPLOAD_DIR / job_id
        if not job_dir.exists():
            return jsonify({"error": "Invalid job_id"}), 400
        files = [str(p.resolve()) for p in job_dir.iterdir()]
    else:
        files = provided_files

    # Emit event
    EVENT_QUEUE.put({
        "id": str(uuid.uuid4()),
        "ts": time.time(),
        "type": "job_accepted",
        "job_id": job_id,
        "payload": {"action": "ingest", "file_count": len(files)}
    })

    # Start background job
    threading.Thread(
        target=_run_ingest_job,
        args=(text_inputs, files, job_id),
        daemon=True
    ).start()

    return jsonify({"job_id": job_id, "status": "started"}), 202


# --------------------------------------------------------------------
# BACKGROUND RAG JOB
# --------------------------------------------------------------------
def _run_rag_job(question: str, k: int, job_id: str):
    pm = get_pipeline_manager()
    pm.callbacks = [SSECallback(job_id=job_id), ConsoleCallback()]

    try:
        response = pm.answer_question(question, k)

        EVENT_QUEUE.put({
            "id": str(uuid.uuid4()),
            "ts": time.time(),
            "type": "rag_result",
            "job_id": job_id,
            "payload": {
                "answer": response.answer,
                "references": response.references
            }
        })
    except Exception as e:
        EVENT_QUEUE.put({
            "id": str(uuid.uuid4()),
            "ts": time.time(),
            "type": "error",
            "job_id": job_id,
            "payload": {"error": str(e)}
        })


@app.route("/api/ask", methods=["POST"])
def api_ask():
    """
    JSON:
    {
        "question": "...",
        "k": 5
    }
    """
    data = request.get_json(silent=True) or {}
    question = data.get("question")
    k = int(data.get("k", 3))

    if not question:
        return jsonify({"error": "question required"}), 400

    job_id = str(uuid.uuid4())

    EVENT_QUEUE.put({
        "id": str(uuid.uuid4()),
        "ts": time.time(),
        "type": "job_accepted",
        "job_id": job_id,
        "payload": {"action": "rag", "question": question}
    })

    threading.Thread(
        target=_run_rag_job,
        args=(question, k, job_id),
        daemon=True
    ).start()

    return jsonify({"job_id": job_id, "status": "started"}), 202


# --------------------------------------------------------------------
# SYNCHRONOUS CHAT (optional)
# --------------------------------------------------------------------
@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.get_json(silent=True) or {}
    msg = data.get("message")
    if not msg:
        return jsonify({"error": "message required"}), 400

    pm = get_pipeline_manager()
    try:
        resp = pm.answer_question(msg, k=5)
        return jsonify({
            "answer": resp.answer,
            "references": resp.references
        }), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# --------------------------------------------------------------------
# SSE EVENTS
# --------------------------------------------------------------------
@app.route("/api/events")
def api_events():
    """
    Streams events added to EVENT_QUEUE
    """

    def stream():
        while True:
            try:
                ev = EVENT_QUEUE.get(timeout=15)
                yield f"data: {json.dumps(ev)}\n\n"
            except Empty:
                yield ": keepalive\n\n"
            except GeneratorExit:
                break

    return Response(stream_with_context(stream()), mimetype="text/event-stream")


# --------------------------------------------------------------------
# RUN APP
# --------------------------------------------------------------------
if __name__ == "__main__":
    print("Flask SSE server running on http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=True, threaded=True, use_reloader=False)
