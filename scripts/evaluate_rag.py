"""
KrishiMitra — RAG Evaluation Script
=====================================
Measures 3 key metrics on a test set of 20 real farming questions.

Metrics:
  1. Retrieval Precision @K  — are the retrieved chunks actually relevant?
  2. Answer Faithfulness     — is the answer grounded in retrieved context (no hallucination)?
  3. Answer Relevancy        — does the answer actually address the question asked?

LLM:   Groq / llama-3.1-8b-instant  (matches your rag_chain.py)
Embed: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2

Run:
  cd /path/to/krishimitra
  source venv/bin/activate
  python scripts/evaluate_rag.py

Output:
  - Prints per-question scores to terminal
  - Saves full results to scripts/eval_results.json
  - Prints final summary table (copy this into your README)
"""

import os
import json
import time
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── 20 Real Test Questions ──────────────────────────────────────────────────
# Mix of: crop diseases, fertilizers, pests, government schemes, Hindi queries
# These cover the main KCC query types so results are representative

TEST_QUESTIONS = [
    # Crop disease
    "What is the treatment for yellow mosaic virus in soybean?",
    "How to control late blight in potato crop?",
    "My wheat crop has rust disease. What should I do?",
    "What causes leaf curl in cotton and how to treat it?",

    # Pest control
    "How to control aphids in mustard crop?",
    "What pesticide should I use for stem borer in rice?",
    "How to prevent whitefly attack in tomato?",

    # Fertilizer & soil
    "What is the recommended fertilizer dose for wheat in Punjab?",
    "How much urea should I apply to paddy per acre?",
    "What is the best time to apply DAP fertilizer in sugarcane?",

    # Irrigation & weather
    "How many times should I irrigate wheat crop in winter?",
    "What is drip irrigation and is it suitable for cotton?",

    # Government schemes
    "What is PM-KISAN scheme and who is eligible?",
    "How can I apply for Kisan Credit Card?",
    "What is the MSP for wheat in 2024?",

    # General agriculture
    "What are the best practices for organic farming of vegetables?",
    "How to increase soil fertility naturally?",

    # Hindi queries (tests multilingual pipeline)
    "गेहूं की फसल में पीला रतुआ रोग का उपचार क्या है?",
    "टमाटर की पत्तियां पीली हो रही हैं, क्या करें?",

    # Edge case — grievance-type question
    "I filed a complaint about PM-KISAN payment not received. Which ministry should I contact?",
]

# ── Faithfulness & Relevancy Judge Prompt ──────────────────────────────────
# We use the LLM itself as a judge (LLM-as-judge pattern)
# This is standard practice in production RAG evaluation (used by LlamaIndex, RAGAS)

FAITHFULNESS_PROMPT = """You are evaluating an AI system's answer for hallucination.

Question: {question}

Retrieved context (what the AI was given):
{context}

AI's answer: {answer}

Task: Score the answer's FAITHFULNESS — is every claim in the answer supported by the context above?
- Score 1.0: Every statement is directly supported by the context
- Score 0.7: Most statements are supported, minor additions from general knowledge
- Score 0.4: Some statements not in context, possible hallucination
- Score 0.0: Answer ignores context entirely or makes up facts

Reply with ONLY a JSON object, nothing else:
{{"score": <float 0.0-1.0>, "reason": "<one sentence explanation>"}}"""

RELEVANCY_PROMPT = """You are evaluating whether an AI answer actually addresses the question.

Question: {question}
AI's answer: {answer}

Task: Score the answer's RELEVANCY — does it actually answer what was asked?
- Score 1.0: Directly and completely answers the question
- Score 0.7: Mostly answers but misses a minor part
- Score 0.4: Partially relevant but incomplete or off-topic
- Score 0.0: Does not answer the question at all

Reply with ONLY a JSON object, nothing else:
{{"score": <float 0.0-1.0>, "reason": "<one sentence explanation>"}}"""


def get_retriever():
    """Load FAISS retriever (same as used in production)."""
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS

    embed_model = os.getenv("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    vectorstore_dir = os.getenv("VECTORSTORE_DIR", "data/vectorstore")
    top_k = int(os.getenv("TOP_K", "5"))

    print(f"Loading embedding model: {embed_model}")
    embeddings = HuggingFaceEmbeddings(
        model_name=embed_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    print(f"Loading FAISS index from: {vectorstore_dir}")
    vectorstore = FAISS.load_local(
        vectorstore_dir,
        embeddings,
        allow_dangerous_deserialization=True,
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k},
    )
    print(f"Retriever ready (top_k={top_k})\n")
    return retriever, top_k


def get_llm():
    """Load Groq LLM (matches your rag_chain.py)."""
    from langchain_groq import ChatGroq

    return ChatGroq(
        model="llama-3.1-8b-instant",
        groq_api_key=os.environ["GROQ_API_KEY"],
        temperature=0.0,
        max_tokens=600,
    )


def get_rag_chain():
    """Load full RAG chain from your existing rag_chain.py."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from api.rag_chain import build_chain, query as rag_query
    print("Building RAG chain...")
    chain, retriever = build_chain()
    return chain, retriever, rag_query


def evaluate_retrieval_precision(retriever, question: str, top_k: int, llm) -> dict:
    """
    Retrieval Precision @K:
    Ask the LLM to judge whether each retrieved chunk is relevant to the question.
    Precision = (relevant chunks) / (total chunks retrieved)
    """
    docs = retriever.invoke(question)

    relevant_count = 0
    chunk_scores = []

    for doc in docs:
        # Ask LLM: is this chunk relevant to the question?
        prompt = f"""Is the following text chunk relevant to answering this farming question?

Question: {question}

Chunk: {doc.page_content[:400]}

Reply with ONLY: {{"relevant": true}} or {{"relevant": false}}"""

        try:
            response = llm.invoke(prompt)
            result = json.loads(response.content.strip())
            is_relevant = result.get("relevant", False)
        except Exception:
            # If JSON parse fails, do keyword overlap heuristic
            q_words = set(question.lower().split())
            chunk_words = set(doc.page_content.lower().split())
            is_relevant = len(q_words & chunk_words) >= 2

        chunk_scores.append(is_relevant)
        if is_relevant:
            relevant_count += 1

    precision = relevant_count / len(docs) if docs else 0.0
    return {
        "precision_at_k": round(precision, 3),
        "relevant_chunks": relevant_count,
        "total_chunks": len(docs),
        "chunk_relevance": chunk_scores,
    }


def evaluate_faithfulness(llm, question: str, context: str, answer: str) -> dict:
    """
    Answer Faithfulness: is every claim in the answer supported by retrieved context?
    Uses LLM-as-judge pattern.
    """
    prompt = FAITHFULNESS_PROMPT.format(
        question=question,
        context=context[:1500],  # truncate to avoid token limits
        answer=answer,
    )
    try:
        response = llm.invoke(prompt)
        result = json.loads(response.content.strip())
        return {
            "faithfulness_score": round(float(result.get("score", 0.5)), 3),
            "reason": result.get("reason", ""),
        }
    except Exception as e:
        return {"faithfulness_score": 0.5, "reason": f"Parse error: {str(e)}"}


def evaluate_relevancy(llm, question: str, answer: str) -> dict:
    """
    Answer Relevancy: does the answer actually address the question?
    Uses LLM-as-judge pattern.
    """
    prompt = RELEVANCY_PROMPT.format(question=question, answer=answer)
    try:
        response = llm.invoke(prompt)
        result = json.loads(response.content.strip())
        return {
            "relevancy_score": round(float(result.get("score", 0.5)), 3),
            "reason": result.get("reason", ""),
        }
    except Exception as e:
        return {"relevancy_score": 0.5, "reason": f"Parse error: {str(e)}"}


def run_evaluation():
    print("=" * 65)
    print("  KrishiMitra RAG Evaluation")
    print("=" * 65)

    # Load components
    retriever, top_k = get_retriever()
    llm = get_llm()
    chain, chain_retriever, rag_query = get_rag_chain()

    results = []
    total = len(TEST_QUESTIONS)

    for i, question in enumerate(TEST_QUESTIONS, 1):
        print(f"\n[{i}/{total}] Q: {question[:70]}...")

        # 1. Run full RAG chain to get answer + sources
        try:
            rag_result = rag_query(chain, chain_retriever, question)
            answer = rag_result.answer
            # Build context string from retrieved source excerpts
            context = "\n\n".join(
                s.get("excerpt", "") for s in rag_result.sources
            )
        except Exception as e:
            print(f"  RAG chain error: {e}")
            answer = "Error"
            context = ""

        print(f"  Answer: {answer[:100]}...")

        # 2. Retrieval Precision @K
        try:
            precision_result = evaluate_retrieval_precision(retriever, question, top_k, llm)
            print(f"  Precision@{top_k}: {precision_result['precision_at_k']} "
                  f"({precision_result['relevant_chunks']}/{precision_result['total_chunks']} chunks relevant)")
        except Exception as e:
            precision_result = {"precision_at_k": 0.0, "relevant_chunks": 0, "total_chunks": top_k}
            print(f"  Precision error: {e}")

        # 3. Faithfulness
        try:
            faith_result = evaluate_faithfulness(llm, question, context, answer)
            print(f"  Faithfulness: {faith_result['faithfulness_score']} — {faith_result['reason'][:80]}")
        except Exception as e:
            faith_result = {"faithfulness_score": 0.5, "reason": str(e)}

        # 4. Relevancy
        try:
            relev_result = evaluate_relevancy(llm, question, answer)
            print(f"  Relevancy: {relev_result['relevancy_score']} — {relev_result['reason'][:80]}")
        except Exception as e:
            relev_result = {"relevancy_score": 0.5, "reason": str(e)}

        results.append({
            "question": question,
            "answer": answer,
            "precision_at_k": precision_result["precision_at_k"],
            "relevant_chunks": precision_result.get("relevant_chunks", 0),
            "total_chunks": precision_result.get("total_chunks", top_k),
            "faithfulness_score": faith_result["faithfulness_score"],
            "faithfulness_reason": faith_result.get("reason", ""),
            "relevancy_score": relev_result["relevancy_score"],
            "relevancy_reason": relev_result.get("reason", ""),
        })

        # Small delay to avoid Groq rate limits
        time.sleep(1.5)

    # ── Save results ──────────────────────────────────────────────────────
    output_path = Path("scripts/eval_results.json")
    output_path.parent.mkdir(exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nFull results saved to {output_path}")

    # ── Summary Table ─────────────────────────────────────────────────────
    avg_precision = sum(r["precision_at_k"] for r in results) / len(results)
    avg_faithfulness = sum(r["faithfulness_score"] for r in results) / len(results)
    avg_relevancy = sum(r["relevancy_score"] for r in results) / len(results)

    print("\n" + "=" * 65)
    print("  EVALUATION SUMMARY")
    print("=" * 65)
    print(f"  Test set size:          {len(results)} questions")
    print(f"  Retrieval Precision@{top_k}: {avg_precision:.3f}  ({avg_precision*100:.1f}%)")
    print(f"  Answer Faithfulness:    {avg_faithfulness:.3f}  ({avg_faithfulness*100:.1f}%)")
    print(f"  Answer Relevancy:       {avg_relevancy:.3f}  ({avg_relevancy*100:.1f}%)")
    print("=" * 65)
    print("\n  Copy the above table into your README under '## Evaluation'\n")

    # ── Low-scoring questions (useful for debugging) ──────────────────────
    print("  Questions needing improvement (faithfulness < 0.6):")
    low = [r for r in results if r["faithfulness_score"] < 0.6]
    if low:
        for r in low:
            print(f"  - [{r['faithfulness_score']}] {r['question'][:70]}")
            print(f"    Reason: {r['faithfulness_reason']}")
    else:
        print("  None — all questions scored ≥ 0.6 faithfulness!")

    return results


if __name__ == "__main__":
    run_evaluation()