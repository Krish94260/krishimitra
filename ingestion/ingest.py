# ingest.py — to be implemented
"""
KrishiMitra — Ingestion Pipeline
Converts cleaned KCC CSV into FAISS vector index.

IMPORTANT: Run AFTER clean.py
Run: python -m ingestion.ingest

Your data stats:
- 566,128 rows | Hindi (73%) + Marathi (18%) + Gujarati (7%)
- Using multilingual model → NO translation needed at index time

Time estimate on CPU:
- ~60–90 minutes for full 566K rows
- Set MAX_ROWS = 50000 for a quick test first (recommended)

Memory: If MemoryError occurs, reduce BATCH_SIZE from 1000 → 200
"""

import os
import pandas as pd
from pathlib import Path
from langchain.schema import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

# ── Config ─────────────────────────────────────────────────────────────────
VECTORSTORE_DIR = Path(os.getenv("VECTORSTORE_DIR", "data/vectorstore"))

# IMPORTANT: multilingual model since your data is 99% non-English
EMBED_MODEL = os.getenv(
    "EMBED_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

BATCH_SIZE = 1000   # reduce to 200 if MemoryError
MAX_ROWS   = None   # set to 50000 for a quick test run; None = all rows

# Path to your cleaned KCC file — update if filename differs
KCC_CLEANED_PATH = "/Users/krishdhamecha/Documents/Project/Setup/krishimitra/data/processed/kcc_cleaned.csv"


# ── Load KCC rows as LangChain Documents ───────────────────────────────────
def load_kcc_as_documents(path: str, max_rows=None) -> list[Document]:
    """
    Load cleaned KCC CSV and convert each row to a LangChain Document.

    A LangChain Document has two parts:
      - page_content : the text to embed  → our 'combined_text' column
      - metadata     : dict of extra info returned alongside the answer
                       (shown as citations in the UI)
    """
    print(f"Loading KCC data from {path}...")
    df = pd.read_csv(path, encoding="utf-8", low_memory=False)

    if max_rows:
        df = df.head(max_rows)
        print(f"  (Capped at {max_rows:,} rows for test run)")

    print(f"  Rows loaded: {len(df):,}")

    docs = []
    skipped = 0

    for _, row in df.iterrows():
        text = str(row.get("combined_text", "")).strip()

        if len(text) < 30:          # skip near-empty rows
            skipped += 1
            continue

        metadata = {
            "source"        : "KCC",
            "doc_type"      : "farmer_qa",
            # store first 200 chars of question for citation display
            "question"      : str(row.get("QueryText",    ""))[:200],
            "crop"          : str(row.get("Crop",         "General")),
            "state"         : str(row.get("StateName",    "Unknown")),
            "district"      : str(row.get("DistrictName", "Unknown")),
            "query_type"    : str(row.get("QueryType",    "General")),
            "answer_lang"   : str(row.get("answer_lang",  "unknown")),
            "state_source"  : str(row.get("_state_source","unknown")),
        }

        docs.append(Document(page_content=text, metadata=metadata))

    print(f"  Documents created : {len(docs):,}")
    print(f"  Rows skipped      : {skipped:,}")
    return docs


# ── Load CPGRAMS Documents (optional — skip if file missing) ───────────────
def load_cpgrams_as_documents(path: str, max_rows=None) -> list[Document]:
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except FileNotFoundError:
        print(f"  CPGRAMS file not found at {path}. Skipping.")
        return []

    if max_rows:
        df = df.head(max_rows)

    print(f"Loading {len(df):,} CPGRAMS rows...")

    docs = []
    for _, row in df.iterrows():
        text = str(row.get("combined_text", "")).strip()
        if len(text) < 30:
            continue

        metadata = {
            "source"          : "CPGRAMS",
            "doc_type"        : "grievance",
            "ministry"        : str(row.get("MinistryName",  "Unknown")),
            "status"          : str(row.get("Status",        "Unknown")),
            "days_to_resolve" : str(row.get("DaysToResolve", "Unknown")),
            "category"        : str(row.get("Category",      "General")),
        }
        docs.append(Document(page_content=text, metadata=metadata))

    print(f"  CPGRAMS documents created: {len(docs):,}")
    return docs


# ── Build FAISS Vector Index ────────────────────────────────────────────────
def build_vectorstore(all_docs: list[Document]):
    """
    Split docs → embed in batches → build + save FAISS index.

    Why split even though rows are already short?
    Some KCC answers are 500+ words. MiniLM has a 512-token limit.
    Splitting with overlap ensures no information is lost at boundaries.

    Chunk 1: tokens  1–512
    Chunk 2: tokens 462–974   (50-token overlap keeps boundary context)
    """

    # ── Step 1: Split ──────────────────────────────────────────────────────
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=512,
        chunk_overlap=50,
        separators=["\n\n", "\n", "। ", ". ", " ", ""],
        # "। " is Hindi/Marathi full-stop — helps split on sentence boundaries
    )

    print("\nSplitting documents into chunks...")
    chunks = splitter.split_documents(all_docs)
    print(f"  Total chunks after splitting: {len(chunks):,}")

    # ── Step 2: Load embedding model ───────────────────────────────────────
    print(f"\nLoading embedding model: {EMBED_MODEL}")
    print("  First run downloads ~420MB model — this is normal, wait for it.")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},        # change to "cuda" if GPU available
        encode_kwargs={"normalize_embeddings": True},
    )

    # ── Step 3: Embed in batches + build FAISS ─────────────────────────────
    total_batches = (len(chunks) // BATCH_SIZE) + 1
    print(f"\nGenerating embeddings — {total_batches} batches of {BATCH_SIZE}...")
    print("  Each batch ~30s on CPU. DO NOT close terminal.\n")

    vectorstore = None

    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i : i + BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1

        print(f"  Batch {batch_num}/{total_batches}  "
              f"(chunks {i:,}–{min(i + BATCH_SIZE, len(chunks)):,})...")

        if vectorstore is None:
            vectorstore = FAISS.from_documents(batch, embeddings)
        else:
            batch_store = FAISS.from_documents(batch, embeddings)
            vectorstore.merge_from(batch_store)     # merge into main index

    # ── Step 4: Save to disk ───────────────────────────────────────────────
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(VECTORSTORE_DIR))

    print(f"\n✅ FAISS index saved to {VECTORSTORE_DIR}/")
    print(f"   {VECTORSTORE_DIR}/index.faiss  ← vector index")
    print(f"   {VECTORSTORE_DIR}/index.pkl    ← metadata mapping")
    return vectorstore


# ── Entry Point ────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # KCC (main dataset)
    kcc_docs = load_kcc_as_documents(
        path=KCC_CLEANED_PATH,
        max_rows=MAX_ROWS,
    )

    # CPGRAMS (optional — skip if not downloaded yet)
    cpgrams_docs = load_cpgrams_as_documents(
        path="data/processed/cpgrams_cleaned.csv",
        max_rows=MAX_ROWS,
    )

    all_docs = kcc_docs + cpgrams_docs
    print(f"\nTotal documents to index: {len(all_docs):,}")

    build_vectorstore(all_docs)

    print("\n🎉 Ingestion complete!")
    print("Next step → python api/rag_chain.py  (terminal RAG test)")