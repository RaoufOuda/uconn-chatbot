# UConn CS Course & Scheduling Chatbot

A  web app that answers questions about UConn Computer Science & Engineering (CSE) courses, prerequisites, and concentrations using:

- **Flask** (Python backend)
- **LangChain** (RAG + conversational memory)
- **Groq** (LLM provider)
- **FAISS + HuggingFace Embeddings** (free, local vector store)
- **Tailwind CSS + vanilla JS** (simple but modern single-page UI)

---

## What the chatbot can do

Example questions:

- “What is CSE 2050 about?”
- “What are the prerequisites for CSE 2500?”
- “What are the requirements for the cybersecurity concentration?”

Features:

- Uses **Retrieval-Augmented Generation (RAG)** over:
  - UConn CSE course catalog
  - UConn BS in CS program requirements page
  - UConn CS concentration page
- Maintains **conversational context** per session:
  - e.g., “What are the prereqs for CSE 2050?” followed by “Okay, suppose I took that, what comes next?”
- Explicitly instructed to **only** use catalog + JSON data for factual answers about UConn CS.

---

## Architecture Overview

**High-level pieces:**

- `app.py` – Flask app with:
  - `GET /` serving the single-page UI
  - `POST /api/chat` for chat interactions
- `chat_chain.py` – RAG pipeline:
  - Loads FAISS vector store and `courses.json`
  - Uses `ChatGroq` via `langchain-groq`
  - Uses `ConversationBufferMemory` for per-session context
- `ingest.py` – one-time ingestion script:
  - Scrapes the three official UConn pages
  - Merges with `data/manual_courses.json`
  - Produces `data/courses.json` and `data/faiss_index/`
- `templates/index.html` – UI layout with Tailwind CSS
- `static/app.js` – small vanilla JS chat client
- `render.yaml` – deployment config for Render

### Data sources

From official UConn pages:

- CSE courses:  
  https://catalog.uconn.edu/undergraduate/courses/cse/
- BS in Computer Science program:  
  https://catalog.uconn.edu/undergraduate/engineering/computer-science-bs/
- Undergraduate course concentrations:  
  https://computing.engineering.uconn.edu/undergraduate/major-programs/undergraduate-course-concentrations/



### Data schema (`data/courses.json`)

`ingest.py` writes `data/courses.json` as a list of objects like:

```json
{
  "course_code": "CSE 2050",
  "title": "Data Structures and Object-Oriented Design",
  "description": "Full catalog description...",
  "prerequisites": ["CSE 1010", "MATH 1132Q"],
  "recommended_prep": "Optional recommended prep text",
  "categories": ["course", "core"],
  "source": "https://catalog.uconn.edu/undergraduate/courses/cse/"
}
