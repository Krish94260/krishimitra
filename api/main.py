"""
KrishiMitra — FastAPI Backend
Run: uvicorn api.main:app --reload --port 8000
Docs: http://localhost:8000/docs
"""

import os
from contextlib import asynccontextmanager
from typing import Optional
from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from api.rag_chain import build_chain, query as rag_query
from ml.grievance_router import GrievanceRouter

load_dotenv()

# ── App State ───────────────────────────────────────────────────────────────
_state = {"chain": None, "retriever": None, "router": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models once at startup."""
    print("🚀 Loading KrishiMitra models...")
    _state["chain"], _state["retriever"] = build_chain()
    _state["router"] = GrievanceRouter.load()
    print("✅ All models loaded. KrishiMitra is ready.")
    yield
    print("👋 Shutting down KrishiMitra.")


app = FastAPI(
    title="KrishiMitra API",
    description="RAG-powered AI assistant for Indian farmers. "
                "Answers agriculture questions in Hindi, Marathi, Gujarati and English.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allows React frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response Schemas ──────────────────────────────────────────────
class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Farmer's question in Hindi, Marathi, Gujarati or English"
    )
    state: Optional[str] = Field(None, description="State name for location context")
    crop:  Optional[str] = Field(None, description="Crop name for targeted retrieval")


class SourceDocument(BaseModel):
    source           : str
    crop             : str
    state            : str
    district         : str
    query_type       : str
    original_question: str
    answer_lang      : str
    excerpt          : str


class QueryResponse(BaseModel):
    answer    : str
    sources   : list[SourceDocument]
    query     : str
    disclaimer: str = (
        "This answer is based on Kisan Call Centre records. "
        "For critical issues, call 1551."
    )


class HealthResponse(BaseModel):
    status      : str
    chain_loaded: bool
    embed_model : str
    top_k       : int


class GrievanceRequest(BaseModel):
    grievance_text: str = Field(..., min_length=10, max_length=2000)
    state         : Optional[str] = None
    category      : Optional[str] = None


class GrievanceResponse(BaseModel):
    predicted_ministry: str
    confidence        : float
    expected_days     : int
    next_steps        : list[str]


# ── Endpoints ───────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
async def health():
    """Check if the system is running."""
    return HealthResponse(
        status       = "healthy" if _state["chain"] else "loading",
        chain_loaded = _state["chain"] is not None,
        embed_model  = os.getenv("EMBED_MODEL", "unknown"),
        top_k        = int(os.getenv("TOP_K", "5")),
    )


@app.post("/query", response_model=QueryResponse)
async def query_endpoint(req: QueryRequest):
    """
    Main RAG endpoint.
    Accepts a farmer's question in any Indian language or English.
    Returns an answer grounded in KCC expert data + source citations.
    """
    if _state["chain"] is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded yet. Try again in 30 seconds."
        )

    # Add crop and state context to query if provided
    question = req.question
    if req.crop:
        question = f"{req.crop} crop: {question}"
    if req.state:
        question = f"{question} (State: {req.state})"

    # Run RAG
    result = rag_query(_state["chain"], _state["retriever"], question)

    return QueryResponse(
        answer  = result.answer,
        sources = [SourceDocument(**s) for s in result.sources],
        query   = req.question,
    )


@app.post("/route-grievance", response_model=GrievanceResponse)
async def route_grievance(req: GrievanceRequest):
    """
    Predict which government ministry should handle a citizen's grievance.
    Returns ministry name, confidence, expected resolution days, and next steps.
    """
    if _state["router"] is None:
        raise HTTPException(status_code=503, detail="Router not loaded.")

    ministry, confidence, days, next_steps = _state["router"].predict(
        text     = req.grievance_text,
        state    = req.state    or "",
        category = req.category or "",
    )

    return GrievanceResponse(
        predicted_ministry = ministry,
        confidence         = round(confidence, 3),
        expected_days      = days,
        next_steps         = next_steps,
    )


@app.get("/stats")
async def stats():
    """System statistics."""
    return {
        "vectorstore_dir"    : os.getenv("VECTORSTORE_DIR"),
        "top_k_retrieval"    : os.getenv("TOP_K"),
        "supported_languages": ["hi", "mr", "gu", "en"],
        "data_sources"       : ["Kisan Call Centre (KCC) — 566K records"],
        "llm"                : "llama-3.1-8b-instant via Groq",
        "embed_model"        : os.getenv("EMBED_MODEL"),
    }