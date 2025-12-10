let CURRENT_JOB_ID = null;
let uploadedFiles = [];

/* -----------------------------------------------------
   UPLOAD
----------------------------------------------------- */
async function uploadFiles() {
    const files = document.getElementById("fileUpload").files;
    if (!files.length) return alert("No files selected");

    const form = new FormData();
    for (let f of files) form.append("files", f);

    let res = await fetch("/api/upload", { method: "POST", body: form });
    let data = await res.json();

    CURRENT_JOB_ID = data.job_id;
    uploadedFiles = data.files;

    document.getElementById("uploadedList").innerHTML =
        "<p>Uploaded: </p><pre>" + JSON.stringify(uploadedFiles, null, 2) + "</pre>";
}

/* -----------------------------------------------------
   INGEST
----------------------------------------------------- */
async function startIngestion() {
    if (!CURRENT_JOB_ID) return alert("Upload files first.");

    const text = document.getElementById("ingestText").value;

    let res = await fetch("/api/ingest", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
            job_id: CURRENT_JOB_ID,
            text_inputs: text ? [text] : []
        })
    });

    let data = await res.json();
    console.log("ingest started:", data);

    document.getElementById("statusText").innerText = "Running";

    startEventStream();  // begin listening for SSE events
}

/* -----------------------------------------------------
   SSE EVENT STREAM
----------------------------------------------------- */
let evtSource = null;

function startEventStream() {
    if (evtSource) evtSource.close();

    evtSource = new EventSource("/api/events");

    evtSource.onmessage = function (event) {
        let ev = JSON.parse(event.data);
        console.log("SSE:", ev);

        if (ev.type === "progress" && ev.payload) {
            let pct = parseFloat(ev.payload.value) || 0;
            document.getElementById("statusPercent").innerText = pct.toFixed(1) + "%";
            document.getElementById("progressBar").style.width = pct + "%";
        }

        if (ev.type === "stage_start") {
            document.getElementById("statusText").innerText = ev.payload.stage || "Working";
        }

        if (ev.type === "stage_end" && ev.payload.stage === "Ingestion") {
            document.getElementById("statusText").innerText = "Complete";
        }

        if (ev.type === "rag_result") {
            appendChatBot(ev.payload.answer, ev.payload.references);
        }
    };
}

/* -----------------------------------------------------
   CHAT
----------------------------------------------------- */
function appendChatUser(msg) {
    const box = document.getElementById("chatBox");
    box.innerHTML += `<div class="chat-msg-user"><b>You:</b> ${msg}</div>`;
    box.scrollTop = box.scrollHeight;
}

function appendChatBot(msg, refs) {
    const box = document.getElementById("chatBox");
    box.innerHTML += `
        <div class="chat-msg-bot"><b>Bot:</b> ${msg}<br>
        <small>Refs: ${JSON.stringify(refs)}</small></div>
    `;
    box.scrollTop = box.scrollHeight;
}

async function sendChat() {
    const input = document.getElementById("chatInput");
    const msg = input.value.trim();
    if (!msg) return;

    appendChatUser(msg);
    input.value = "";

    let res = await fetch("/api/ask", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({ question: msg, k: 5 })
    });

    let data = await res.json();
    console.log("Chat response:", data);
}
