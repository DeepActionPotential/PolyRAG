# app.py
import os
import uuid
import json
import time
import threading
import shutil
import traceback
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
from pipeline.pipeline_manager import PipelineManager
from cores.flask_sse import SSECallback, EVENT_QUEUE
from cores.callbacks import ConsoleCallback   # optional console logging

from dotenv import load_dotenv
load_dotenv()

# --------------------------------------------------------------------
# CONFIGURATION
# --------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.resolve()
UPLOAD_DIR = PROJECT_ROOT / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

# Where FAISS index is saved
INDEX_DIR = PROJECT_ROOT / "rag_index"
INDEX_DIR.mkdir(exist_ok=True)

# EXTENDED allowed extensions
ALLOWED_EXTENSIONS = {
    "jpg", "jpeg", "png",
    "mp3", "wav", "m4a",
    "pdf",
    "txt", "docx", "pptx"   # ← new
}

DB_EXTENSIONS = {".bin", ".json"}  # DB files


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

pm = get_pipeline_manager()

# --------------------------------------------------------------------
# UTILITIES
# --------------------------------------------------------------------
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def detect_file_category(filename: str) -> str:
    """
    Returns a human-friendly file-type label for logs.
    """
    ext = filename.lower().split(".")[-1]

    if ext in {"jpg", "jpeg", "png"}:
        return "image"
    if ext in {"mp3", "wav", "m4a"}:
        return "audio"
    if ext == "pdf":
        return "pdf"
    if ext == "txt":
        return "text"
    if ext == "docx":
        return "word_document"
    if ext == "pptx":
        return "powerpoint"
    return "unknown"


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
# DATABASE MANAGEMENT
# --------------------------------------------------------------------
@app.route("/api/database/save", methods=["GET", "POST"])
def api_save_database():
    pm = get_pipeline_manager()
    try:
        pm.index.save(str(INDEX_DIR))

        # Create zip archive
        archive_base = PROJECT_ROOT / "rag_index_backup"
        shutil.make_archive(str(archive_base), "zip", str(INDEX_DIR))

        zip_path = PROJECT_ROOT / "rag_index_backup.zip"

        return send_file(
            str(zip_path),
            mimetype="application/zip",
            as_attachment=True,
            download_name="rag_database.zip",
        )

    except Exception as e:
        tb = traceback.format_exc()
        print(f"Error saving database: {e}\n{tb}")
        return jsonify({"error": str(e), "traceback": tb}), 500


@app.route("/api/database/load", methods=["POST"])
def api_load_database():
    pm = get_pipeline_manager()
    files = request.files.getlist("files")

    if not files:
        return jsonify({"error": "No files uploaded"}), 400

    try:
        count = 0
        for f in files:
            if allowed_db_file(f.filename):
                filename = secure_filename(f.filename)
                save_path = INDEX_DIR / filename
                f.save(save_path)
                count += 1

        if count == 0:
            return jsonify({"error": "No valid .bin/.json files"}), 400

        pm.index.load(str(INDEX_DIR))
        return jsonify({"status": "loaded", "file_count": count}), 200

    except Exception as e:
        tb = traceback.format_exc()
        print(f"Error loading database: {e}\n{tb}")
        return jsonify({"error": str(e), "traceback": tb}), 500


# --------------------------------------------------------------------
# FILE UPLOAD
# --------------------------------------------------------------------
@app.route("/api/upload", methods=["POST"])
def api_upload():
    files = request.files.getlist("files")
    if not files:
        return jsonify({"error": "No files uploaded"}), 400

    job_id = str(int(time.time()))
    job_dir = UPLOAD_DIR / job_id
    job_dir.mkdir(exist_ok=True)

    saved_files = []
    categorized = []

    for f in files:
        if allowed_file(f.filename):
            filename = secure_filename(f.filename)
            category = detect_file_category(filename)

            fp = job_dir / filename
            f.save(fp)
            saved_files.append(str(fp))

            categorized.append({"file": filename, "type": category})

    # Enhanced logging event
    EVENT_QUEUE.put(
        {
            "id": str(uuid.uuid4()),
            "ts": time.time(),
            "type": "log",
            "job_id": job_id,
            "payload": {
                "message": f"Uploaded {len(saved_files)} files",
                "files": categorized
            },
        }
    )

    return jsonify({"job_id": job_id, "files": saved_files}), 200


# --------------------------------------------------------------------
# BACKGROUND INGEST JOB
# --------------------------------------------------------------------
def _run_ingest_job(text_inputs: List[str], files: List[str], job_id: str):
    pm.callbacks = [SSECallback(job_id=job_id), ConsoleCallback()]

    try:
        existing_files = []
        missing_files = []
        categorized_files = []

        for p in files:
            try:
                pp = Path(p)
                if pp.exists() and pp.is_file():
                    existing_files.append(str(pp.resolve()))
                    categorized_files.append({
                        "file": str(pp.name),
                        "path": str(pp),
                        "type": detect_file_category(pp.name)
                    })
                else:
                    missing_files.append(str(p))
            except Exception:
                missing_files.append(str(p))

        EVENT_QUEUE.put({
            "id": str(uuid.uuid4()),
            "ts": time.time(),
            "type": "log",
            "job_id": job_id,
            "payload": {
                "message": (
                    f"Starting ingestion. files_found={len(existing_files)}, "
                    f"missing={len(missing_files)}"
                ),
                "categorized_files": categorized_files,
                "missing": missing_files,
            },
        })

        if missing_files:
            EVENT_QUEUE.put({
                "id": str(uuid.uuid4()),
                "ts": time.time(),
                "type": "log",
                "job_id": job_id,
                "payload": {"message": f"Missing files skipped: {missing_files}"},
            })

        pm.ingest(text_inputs, existing_files)

        EVENT_QUEUE.put({
            "id": str(uuid.uuid4()),
            "ts": time.time(),
            "type": "log",
            "job_id": job_id,
            "payload": {"message": "PipelineManager.ingest completed successfully"},
        })

    except Exception as e:
        tb = traceback.format_exc()
        EVENT_QUEUE.put({
            "id": str(uuid.uuid4()),
            "ts": time.time(),
            "type": "error",
            "job_id": job_id,
            "payload": {"error": str(e), "traceback": tb, "files": files},
        })
        EVENT_QUEUE.put({
            "id": str(uuid.uuid4()),
            "ts": time.time(),
            "type": "log",
            "job_id": job_id,
            "payload": {"message": f"Ingest failed: {str(e)}"},
        })
        print(f"[_run_ingest_job] Exception: {e}\n{tb}")


@app.route("/api/ingest", methods=["POST"])
def api_ingest():
    data = request.get_json(silent=True) or {}
    job_id = data.get("job_id") or str(uuid.uuid4())
    text_inputs = data.get("text_inputs", [])
    provided_files = data.get("files", [])

    if data.get("job_id"):
        job_dir = UPLOAD_DIR / job_id
        if not job_dir.exists():
            return jsonify({"error": "Invalid job_id"}), 400
        files = [str(p.resolve()) for p in job_dir.iterdir()]
    else:
        files = provided_files

    EVENT_QUEUE.put({
        "id": str(uuid.uuid4()),
        "ts": time.time(),
        "type": "job_accepted",
        "job_id": job_id,
        "payload": {"action": "ingest", "file_count": len(files)},
    })

    threading.Thread(target=_run_ingest_job, args=(text_inputs, files, job_id), daemon=True).start()

    return jsonify({"job_id": job_id, "status": "started"}), 202


# --------------------------------------------------------------------
# BACKGROUND RAG JOB
# --------------------------------------------------------------------
def _run_rag_job(question: str, k: int, job_id: str):
    pm = get_pipeline_manager()
    pm.callbacks = [SSECallback(job_id=job_id), ConsoleCallback()]

    try:
        response = pm.answer_question(question, k)

        try:
            print(f"[DEBUG _run_rag_job] raw response repr: {repr(response)}")
        except Exception:
            pass

        EVENT_QUEUE.put({
            "id": str(uuid.uuid4()),
            "ts": time.time(),
            "type": "debug_response",
            "job_id": job_id,
            "payload": {"repr": str(repr(response))[:2000]},
        })

        answer_text = ""
        references = []

        if response is not None:
            if hasattr(response, "answer"):
                answer_text = getattr(response, "answer") or ""
            else:
                answer_text = str(response) or ""

            if hasattr(response, "references"):
                references = getattr(response, "references") or []

        if not answer_text.strip():
            err_msg = f"Empty LLM response. Raw repr={repr(response)}"
            EVENT_QUEUE.put({
                "id": str(uuid.uuid4()),
                "ts": time.time(),
                "type": "error",
                "job_id": job_id,
                "payload": {"error": err_msg},
            })
            print(f"[_run_rag_job] {err_msg}")
            return

        EVENT_QUEUE.put({
            "id": str(uuid.uuid4()),
            "ts": time.time(),
            "type": "rag_result",
            "job_id": job_id,
            "payload": {"answer": answer_text, "references": references},
        })

    except Exception as e:
        tb = traceback.format_exc()
        EVENT_QUEUE.put({
            "id": str(uuid.uuid4()),
            "ts": time.time(),
            "type": "error",
            "job_id": job_id,
            "payload": {"error": str(e), "traceback": tb},
        })
        print(f"[_run_rag_job] Exception: {e}\n{tb}")


@app.route("/api/ask", methods=["POST"])
def api_ask():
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
        "payload": {"action": "rag", "question": question},
    })

    threading.Thread(target=_run_rag_job, args=(question, k, job_id), daemon=True).start()

    return jsonify({"job_id": job_id, "status": "started"}), 202


# --------------------------------------------------------------------
# SYNC CHAT (optional)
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
        return jsonify({"answer": resp.answer, "references": resp.references}), 200
    except Exception as e:
        tb = traceback.format_exc()
        return jsonify({"error": str(e), "traceback": tb}), 500


# --------------------------------------------------------------------
# SSE EVENT STREAM
# --------------------------------------------------------------------
@app.route("/api/events")
def api_events():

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
# RUN
# --------------------------------------------------------------------
if __name__ == "__main__":
    print("Flask SSE server running on http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=True, threaded=True, use_reloader=False)
