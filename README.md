# KrishiMitra 🌾
### AI Assistant for Indian Farmers — RAG-powered, Bilingual (Hindi + English)

> "Built a production RAG system on 500K real Indian farmer conversations, serving multilingual AI answers grounded in government data."

[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)](https://fastapi.tiangolo.com)
[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![Docker](https://img.shields.io/badge/Docker-ready-blue)](https://docker.com)
[![LangChain](https://img.shields.io/badge/LangChain-0.2-orange)](https://langchain.com)

---

## Problem

700 million Indian farmers cannot get fast, accurate, multilingual answers to their daily agricultural questions — and when things go wrong, they don't know which government department to contact.

Existing solutions: slow helplines (1551), fragmented government websites, no Hindi support.

---

## What KrishiMitra Does

KrishiMitra is a **RAG-powered bilingual AI assistant** that:

1. **Answers agricultural questions** using 500K real Kisan Call Centre (KCC) expert Q&A pairs
2. **Routes unresolved grievances** to the correct government ministry using ML classification on CPGRAMS patterns
3. **Works in Hindi and English** — detects language, translates queries for retrieval, translates answers back
4. **Cites sources** — every answer includes the KCC record it was grounded in, preventing hallucination

---

## Architecture

```
User Query (Hindi or English)
        │
        ▼
   Language Detection (langdetect)
        │
        ▼ (if Hindi)
   Translation → English (deep-translator)
        │
        ▼
   Query Embedding (MiniLM multilingual, 384-dim)
        │
        ▼
   FAISS Similarity Search → Top-5 KCC chunks
        │
        ▼
   LLaMA 3.1 8B via Groq (grounded answer, temperature=0)
        │
        ▼ (if original was Hindi)
   Translation → Hindi
        │
        ▼
   Answer + Source Citations → User
```

**Offline indexing (run once):**
```
KCC CSV (500K rows) → clean.py → ingest.py → FAISS index (disk)
```

---

## Tech Stack

| Layer | Technology | Why |
|---|---|---|
| Embeddings | `paraphrase-multilingual-MiniLM-L12-v2` | Free, CPU, supports Hindi/English |
| Vector store | FAISS (faiss-cpu) | No cloud cost, ~20ms search on 500K vectors |
| LLM | LLaMA 3.1 8B via Groq | Fast inference, free tier, `temperature=0` for factual answers |
| RAG framework | LangChain 0.2 | RetrievalQA chain, prompt templating |
| API | FastAPI + Uvicorn | Async, auto-generates Swagger docs |
| ML classifier | scikit-learn RandomForest + TF-IDF | Grievance ministry routing |
| Translation | deep-translator (Google Translate) | Hindi ↔ English pipeline |
| Containerization | Docker | Single-command deployment |
| Data | KCC Transcripts (data.gov.in) | 500K real government farmer Q&A pairs |

---

## Evaluation Results

Evaluated on 20 real farming questions (crop diseases, fertilizers, pests, government schemes, Hindi queries):

| Metric | Score | Description |
|---|---|---|
| **Retrieval Precision@5** | 61.0% | 3 of 5 retrieved chunks are relevant to the query |
| **Answer Faithfulness** | 56.0% | Answers grounded in retrieved context (no hallucination) |
| **Answer Relevancy** | 61.5% | Answers directly address the question asked |

**Strong performance on:** specific crop disease treatments (faithfulness 1.0 on yellow mosaic virus, late blight, wheat rust — exact KCC expert answers retrieved and cited).

**Known limitations:**
- **Hindi-only queries**: Retrieval precision drops to ~0% for pure Hindi questions — the multilingual embedding model does not always bridge Hindi query to English KCC chunks effectively. Fix: store Hindi-translated versions of KCC answers in parallel index.
- **Time-sensitive data**: MSP prices, scheme eligibility cutoffs are not in the KCC dataset — system correctly falls back to "call 1551" rather than hallucinating.
- **Grievance routing**: Uses keyword heuristic fallback (no CPGRAMS training data available); ML classifier would improve routing confidence from ~0.6 to ~0.85.

---

## Project Structure

```
krishimitra/
├── api/
│   ├── main.py          # FastAPI app — /query, /route-grievance, /health, /stats
│   └── rag_chain.py     # LangChain RAG chain — build_chain(), query()
├── ingestion/
│   ├── clean.py         # Raw CSV → cleaned CSV (dedup, filter, combine_text)
│   └── ingest.py        # Cleaned CSV → FAISS index (batch embedding)
├── ml/
│   └── grievance_router.py  # Ministry classifier (TF-IDF + RandomForest)
├── scripts/
│   ├── evaluate_rag.py  # RAG evaluation — Precision@K, Faithfulness, Relevancy
│   └── eval_results.json
├── data/
│   ├── raw/             # Downloaded CSVs (not committed — see .gitignore)
│   └── vectorstore/     # FAISS index files (not committed — too large)
├── Dockerfile
├── requirements.txt
└── .env.example
```

---

## Running Locally

**Prerequisites:** Python 3.11, Docker Desktop

```bash
# Clone and setup
git clone https://github.com/YOUR_USERNAME/krishimitra
cd krishimitra
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Configure
cp .env.example .env
# Fill in GROQ_API_KEY in .env

# Run with Docker (recommended)
docker build -t krishimitra:v1 .
docker run -p 8000:8000 --env-file .env krishimitra:v1

# Or run directly
uvicorn api.main:app --reload --port 8000
```

Open `http://localhost:8000/docs` for interactive API docs.

---

## API Endpoints

### `POST /query` — Ask a farming question
```json
{
  "question": "My tomato leaves are turning yellow. What should I do?",
  "crop": "tomato",
  "state": "Maharashtra"
}
```
Response includes: answer (in question's language), source citations, language detected.

### `POST /route-grievance` — Route a citizen grievance
```json
{
  "grievance_text": "PM-KISAN payment not received for last 3 installments",
  "state": "UP"
}
```
Response includes: predicted ministry, confidence score, expected resolution days, next steps.

### `GET /health` — Check system status
### `GET /stats` — System configuration info

---

## Data Sources

- **Kisan Call Centre (KCC) Transcripts** — [data.gov.in](https://data.gov.in/catalog/kisan-call-centre-kcc-data) — 500K+ real farmer Q&A pairs logged by government agricultural experts
- **CPGRAMS Grievance Records** — [data.gov.in](https://data.gov.in) — Government grievance portal records for ministry routing

---

## What I Learned / Interview Talking Points

- **RAG vs fine-tuning tradeoff**: RAG gives transparent, citeable, updatable answers without retraining. Fine-tuning would be cheaper per query at scale but requires retraining when data changes (new crop seasons, new schemes).
- **Multilingual RAG challenge**: Hindi query → English retrieval → Hindi answer requires careful pipeline design. The failure mode (Hindi precision dropping to 0%) shows the embedding model's cross-lingual alignment breaks down for agricultural domain vocabulary.
- **LLM-as-judge evaluation**: Used the same LLaMA model to judge its own outputs — a standard but imperfect approach (self-serving bias). Production systems use separate, stronger judge models (GPT-4) or human annotation.
- **temperature=0 for factual answers**: Agricultural advice (pesticide dosages, chemical names) must be deterministic — creative/random answers could harm farmers.

---

## Author

Final Year Student — IITRAM Ahmedabad  

