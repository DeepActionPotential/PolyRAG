# app.py
import os
import uuid
import json
import time
import threading
import shutil
from pathlib import Path
from typing import Dict, Any, Optional, List
from queue import Empty

from flask import (
    Flask, request, jsonify, Response,
    send_from_directory, render_template, stream_with_context,
    send_file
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

# Define where the FAISS index will be saved/loaded on disk
INDEX_DIR = PROJECT_ROOT / "rag_index"
INDEX_DIR.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "mp3", "wav", "m4a", "pdf"}
DB_EXTENSIONS = {".bin", ".json"} # Extensions allowed for DB loading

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
                faiss_index_path=str(INDEX_DIR),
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

def allowed_db_file(filename: str) -> bool:
    return any(filename.endswith(ext) for ext in DB_EXTENSIONS)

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
# DATABASE MANAGEMENT (Fixed & Explorer-Enabled)
# --------------------------------------------------------------------
@app.route("/api/database/save", methods=["GET", "POST"])
def api_save_database():
    """
    1. Saves the current in-memory index to disk (rag_index folder).
    2. Zips that folder.
    3. Sends the Zip to the client (triggering 'Save As' explorer).
    """
    pm = get_pipeline_manager()
    try:
        # 1. Save to local disk first
        pm.index.save(str(INDEX_DIR))
        
        # 2. Create a zip archive of the INDEX_DIR
        # This creates 'rag_index_backup.zip' in PROJECT_ROOT
        archive_base = PROJECT_ROOT / "rag_index_backup"
        shutil.make_archive(str(archive_base), 'zip', str(INDEX_DIR))
        
        zip_path = PROJECT_ROOT / "rag_index_backup.zip"
        
        # 3. Send file to browser
        return send_file(
            str(zip_path),
            mimetype='application/zip',
            as_attachment=True,
            download_name='rag_database.zip'
        )

    except Exception as e:
        print(f"Error saving database: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/database/load", methods=["POST"])
def api_load_database():
    """
    1. Accepts uploaded DB files (faiss_index.bin, metadata.json).
    2. Overwrites them in the local rag_index folder.
    3. Reloads the PipelineManager index from that folder.
    """
    pm = get_pipeline_manager()
    files = request.files.getlist("files")
    
    if not files:
        return jsonify({"error": "No files uploaded"}), 400

    try:
        # 1. Save uploaded files to INDEX_DIR
        count = 0
        for f in files:
            if allowed_db_file(f.filename):
                filename = secure_filename(f.filename)
                save_path = INDEX_DIR / filename
                f.save(save_path)
                count += 1
        
        if count == 0:
            return jsonify({"error": "No valid database files (.bin, .json) found"}), 400

        # 2. Reload index from disk
        pm.index.load(str(INDEX_DIR))
        
        return jsonify({"status": "loaded", "file_count": count}), 200

    except Exception as e:
        print(f"Error loading database: {e}")
        return jsonify({"error": str(e)}), 500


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
    # keep existing callbacks for console + SSE
    pm.callbacks = [SSECallback(job_id=job_id), ConsoleCallback()]

    try:
        # get response from pipeline
        response = pm.answer_question(question, k)

        # -- DEBUG: print full repr to server log so we can inspect the object --
        try:
            print(f"[DEBUG _run_rag_job] raw response repr: {repr(response)}")
            # If response is a pydantic model, dump its dict safely:
            try:
                rdict = getattr(response, "dict", None)
                if callable(rdict):
                    print(f"[DEBUG _run_rag_job] response dict: {response.dict()}")
            except Exception:
                pass
        except Exception:
            # best-effort; never crash here
            pass

        # -- DEBUG: broadcast a small debug event (so browser SSE receives it) --
        EVENT_QUEUE.put({
            "id": str(uuid.uuid4()),
            "ts": time.time(),
            "type": "debug_response",
            "job_id": job_id,
            "payload": {"repr": str(repr(response))[:2000]}
        })

        # Safely extract answer text and references
        answer_text = ""
        references = []
        if response is not None:
            # prefer `.answer` attribute if present
            if hasattr(response, "answer"):
                try:
                    answer_text = getattr(response, "answer") or ""
                except Exception:
                    answer_text = ""
            else:
                # fallback to str()
                try:
                    answer_text = str(response) or ""
                except Exception:
                    answer_text = ""

            # references if present
            if hasattr(response, "references"):
                try:
                    references = getattr(response, "references") or []
                except Exception:
                    references = []

        # If answer empty or whitespace -> emit explicit error event (so UI doesn't show blank)
        if not isinstance(answer_text, str) or not answer_text.strip():
            # Build helpful error text (include short repr)
            short_repr = (repr(response)[:200] + "...") if response is not None else "None"
            err_msg = f"Empty LLM response. Raw: {short_repr}"
            EVENT_QUEUE.put({
                "id": str(uuid.uuid4()),
                "ts": time.time(),
                "type": "error",
                "job_id": job_id,
                "payload": {"error": err_msg}
            })
            # Also log to console
            print(f"[_run_rag_job] {err_msg}")
            return

        # Otherwise emit successful rag_result
        EVENT_QUEUE.put({
            "id": str(uuid.uuid4()),
            "ts": time.time(),
            "type": "rag_result",
            "job_id": job_id,
            "payload": {
                "answer": answer_text,
                "references": references
            }
        })

    except Exception as e:
        # Emit error event if anything else blows up
        EVENT_QUEUE.put({
            "id": str(uuid.uuid4()),
            "ts": time.time(),
            "type": "error",
            "job_id": job_id,
            "payload": {"error": str(e)}
        })
        print(f"[_run_rag_job] Exception: {e}")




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