# PolyRAG — Retrieval-Augmented Intelligence Pipeline

A production-grade ingestion, indexing, and conversational retrieval system.

---

## 1. Introduction

PolyRAG is a modular, high-performance Retrieval-Augmented Generation (RAG) pipeline designed to ingest large volumes of unstructured material—including PDFs, scanned documents, images, PowerPoints, Word documents, text files, and audio—and convert them into a structured knowledge index that can be queried in real time.

PolyRAG includes a fully responsive, modern UI and is equipped with live ingestion logs, document previews, OCR support (Doctr), and RAG question-answering with streaming responses.

---

## 2. Business Value

Many organizations hold immense value in internal documentation, but the information is locked away in static formats such as PDFs, training manuals, compliance documentation, policies, medical reports, research studies, slide decks, or handwritten scans.

PolyRAG transforms these unstructured documents into a queryable intelligence layer.

### Key benefits for business environments

#### Accelerated Knowledge Access

Teams can ask natural language questions and receive answers grounded in their own documents. No need to manually search through files.

#### Improved Operational Efficiency

Departments working with large volumes of documents (legal, healthcare, compliance, engineering, customer service) reduce man-hours spent locating information.

#### Higher Accuracy in Decision-Making

Answers are directly tied to citations, ensuring traceability and reducing the risk of misinformation.

#### Enables AI Integration at Scale

PolyRAG provides the ingestion and retrieval backbone required for deploying AI copilots across an organization.

#### Works with Any Document — Even Scanned

OCR support allows enterprises to digitize and extract insights from legacy material.

---

## 3. Demo Screenshots

After running the system, the interface appears as shown below.

### Home / Chat Interface

![UI Screenshot](demo/1.png)

### Sidebar and Knowledge Base

![UI Screenshot](demo/2.png)

### Upload & Ingest Documents

![UI Screenshot](demo/3.png)

### Live System Logs

![UI Screenshot](demo/4.png)

### Streaming RAG Answers

![UI Screenshot](demo/5.png)

### Completed Ingestion + Interacting with Knowledge

![UI Screenshot](demo/6.png)

---

## 4. Features

### Document Ingestion

* PDF (digital and scanned)
* DOCX
* PPTX
* TXT
* Images with OCR (Doctr)
* Audio transcription

### OCR Capabilities

* High-accuracy OCR using Doctr
* Automatic fallback when PDFs contain no digital text
* Page-by-page extraction logs and progress events

### RAG Engine

* Embeds documents into vector storage
* Handles multi-document retrieval
* Streams LLM tokens in real time
* Displays source citations for transparency

### Modern UI

* Dark theme
* Chat interface with streaming assistant output
* Live ingestion logs
* Collapsible sidebar
* Progress indicators
* File ingestion status per page

---

## 5. Architecture Overview

```
documents → InputManager → chunker → embedding service → vector DB
                                                       ↓
                                             retrieval engine
                                                       ↓
                                               LLM answer generator
                                                       ↓
                                                streaming UI chat
```

### Key Components

| Component          | Responsibility                                    |
| ------------------ | ------------------------------------------------- |
| `InputManager`     | Converts all document types into text chunks      |
| `OCRService`       | Extracts text from images and scanned PDFs        |
| `EmbeddingService` | Generates vector embeddings                       |
| `VectorDB`         | Stores embeddings and supports similarity search  |
| `RAGService`       | Performs retrieval and LLM-based answer synthesis |
| `Flask API`        | Backend REST and SSE event layer                  |
| `index.html`       | Frontend interface with logs, chat, controls      |

---

## 6. Requirements

### Software

* Python 3.10+
* pip
* Node (optional, only if extending the frontend)

### Libraries

Main backend dependencies include:

```
flask
python-dotenv
PyPDF2
pymupdf
Pillow
docx
python-pptx
sentence-transformers
faiss-cpu (or another vector DB)
torch
doctr
openai or local LLM provider
```

---

## 7. Project Setup

### Clone the repository

```bash
git clone https://github.com/your-org/poly-rag.git
cd poly-rag
```

### Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate     # Mac/Linux
venv\Scripts\activate        # Windows
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Add environment variables

Create a `.env` file:

```
OPENAI_API_KEY=your_key
EMBEDDING_MODEL=sentence-transformers/all-mpnet-base-v2
LLM_MODEL=gpt-4.1-mini
```

### Run the backend

```bash
python app.py
```

### Open the UI

Visit:

```
http://localhost:5000
```

---

## 8. How to Use

### Step 1 — Upload Documents

Drag or select files in the sidebar.

### Step 2 — Start Ingestion

Click "Upload & Ingest".
You will see:

* Page-by-page extraction logs
* OCR events
* Progress indicator

### Step 3 — Ask Questions

Use the chat box to query the knowledge base.
The assistant streams the answer with citations.

### Step 4 — Save or Load the Vector Database

The sidebar allows exporting the internal index.

---

## 9. API Reference

### POST `/api/upload`

Upload one or more documents.

### POST `/api/ingest`

Triggers ingestion job.

### POST `/api/ask`

Asks a question against the vector store.

Body:

```json
{
  "question": "What is the policy on...",
  "k": 5
}
```

### Event Stream `/api/events`

Returns:

* progress events
* OCR events
* page_start, page_text, page_ocr, page_done
* LLM token streaming
