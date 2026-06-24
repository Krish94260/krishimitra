# # rag_chain.py — to be implemented
# """
# KrishiMitra — RAG Chain
# The core intelligence of KrishiMitra.

# Run as terminal test: python api/rag_chain.py
# You will see real answers grounded in KCC data.

# How it works:
# 1. Load FAISS index from disk
# 2. Farmer asks a question
# 3. Convert question to vector (same model used in ingest.py)
# 4. FAISS finds 5 most similar KCC chunks
# 5. Send chunks + question to GPT-3.5-turbo
# 6. GPT answers using ONLY those chunks
# 7. Return answer + source citations
# """

# import os
# from dataclasses import dataclass, field
# from pathlib import Path
# from dotenv import load_dotenv
# from langchain_groq import ChatGroq
# from langchain_community.vectorstores import FAISS
# from langchain_openai import ChatOpenAI
# from langchain.chains import RetrievalQA
# from langchain.prompts import PromptTemplate

# load_dotenv()

# # ── Config ─────────────────────────────────────────────────────────────────
# VECTORSTORE_DIR = Path(os.getenv("VECTORSTORE_DIR", "data/vectorstore"))
# EMBED_MODEL     = os.getenv(
#     "EMBED_MODEL",
#     "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# )
# TOP_K = int(os.getenv("TOP_K", "5"))


# # ── System Prompt ───────────────────────────────────────────────────────────
# # This is the most important part.
# # It tells GPT exactly what to do and what NOT to do.
# SYSTEM_PROMPT = """You are KrishiMitra (कृषि मित्र), an expert AI assistant
# for Indian farmers and rural citizens.

# You have access to real expert answers from India's Kisan Call Centre (KCC) —
# a government helpline where agricultural experts answer farmer questions daily.

# STRICT RULES you must follow:
# 1. Answer ONLY using the context provided below. Do not use any outside knowledge.
# 2. If the answer is NOT in the context, say exactly:
#    "मुझे इस सवाल का जवाब डेटाबेस में नहीं मिला। कृपया 1551 (किसान कॉल सेंटर) पर कॉल करें।"
# 3. Answer in the SAME LANGUAGE as the question:
#    - Question in Hindi → answer in Hindi
#    - Question in English → answer in English
#    - Question in Marathi → answer in Marathi
# 4. Be specific — include crop names, chemical names, dosages if present in context.
# 5. Keep answers to 3–5 sentences unless more detail is clearly needed.
# 6. Never make up chemical names, quantities, or government schemes.

# Context from KrishiMitra database (real KCC expert answers):
# {context}

# Farmer's question: {question}

# Answer:"""


# # ── Data classes ────────────────────────────────────────────────────────────
# @dataclass
# class KrishiMitraAnswer:
#     answer  : str
#     sources : list = field(default_factory=list)
#     query   : str  = ""
#     language: str  = "en"


# # ── Build chain (called ONCE at startup) ────────────────────────────────────
# def build_chain():
#     """
#     Load FAISS index + embedding model + LLM and wire them together.
#     Call this once and reuse the chain for all queries.
#     """

#     # Use updated import to avoid deprecation warning
#     try:
#         from langchain_huggingface import HuggingFaceEmbeddings
#     except ImportError:
#         from langchain_community.embeddings import HuggingFaceEmbeddings

#     print("Loading embedding model...")
#     embeddings = HuggingFaceEmbeddings(
#         model_name=EMBED_MODEL,
#         model_kwargs={"device": "cpu"},
#         encode_kwargs={"normalize_embeddings": True},
#     )

#     print("Loading FAISS index from disk...")
#     vectorstore = FAISS.load_local(
#         str(VECTORSTORE_DIR),
#         embeddings,
#         allow_dangerous_deserialization=True,
#         # Safe because we generated this file ourselves
#     )

#     # Retriever: find TOP_K most similar chunks for any query
#     retriever = vectorstore.as_retriever(
#         search_type="similarity",
#         search_kwargs={"k": TOP_K},
#     )




#     llm = ChatGroq(
#         model="llama-3.1-8b-instant",
#         temperature=0.0,
#         groq_api_key=os.environ["GROQ_API_KEY"],
#         max_tokens=500,
#     )
#     prompt = PromptTemplate(
#         input_variables=["context", "question"],
#         template=SYSTEM_PROMPT,
#     )

#     # RetrievalQA chain:
#     # "stuff" mode = take all retrieved chunks, stuff them into one prompt
#     # Works well because our chunks are short (512 tokens each)
#     chain = RetrievalQA.from_chain_type(
#         llm=llm,
#         chain_type="stuff",
#         retriever=retriever,
#         return_source_documents=True,
#         chain_type_kwargs={"prompt": prompt},
#     )

#     print("✅ KrishiMitra RAG chain ready!\n")
#     return chain


# # ── Query function ──────────────────────────────────────────────────────────
# def query(chain, question: str) -> KrishiMitraAnswer:
#     """
#     Ask a question. Returns answer + source KCC records used.
#     No translation needed — multilingual model handles Hindi/Marathi/Gujarati directly.
#     """
#     result = chain.invoke({"query": question})

#     # Deduplicate sources by (source + original question) pair
#     sources = []
#     seen    = set()

#     for doc in result.get("source_documents", []):
#         m   = doc.metadata
#         key = (m.get("source", ""), m.get("question", "")[:50])

#         if key not in seen:
#             seen.add(key)
#             sources.append({
#                 "source"           : m.get("source",     "KCC"),
#                 "doc_type"         : m.get("doc_type",   "farmer_qa"),
#                 "crop"             : m.get("crop",        ""),
#                 "state"            : m.get("state",       ""),
#                 "district"         : m.get("district",    ""),
#                 "query_type"       : m.get("query_type",  ""),
#                 "original_question": m.get("question",    ""),
#                 "answer_lang"      : m.get("answer_lang", ""),
#                 "excerpt"          : doc.page_content[:300] + "...",
#             })

#     return KrishiMitraAnswer(
#         answer=result["result"],
#         sources=sources,
#         query=question,
#     )


# # ── Terminal Test ───────────────────────────────────────────────────────────
# if __name__ == "__main__":

#     print("=" * 60)
#     print("   KrishiMitra — Terminal RAG Test")
#     print("=" * 60)

#     chain = build_chain()

#     test_questions = [
#         # English
#         "What is the best fertilizer for wheat crop?",
#         "How to control aphids in mustard crop?",
#         "My tomato leaves are turning yellow. What should I do?",
#         # Hindi
#         "गेहूं की फसल में पीलापन क्यों आता है?",
#         "टमाटर में कौन सा खाद डालें?",
#         # Marathi
#         "कापूस पिकावर कोणते कीटकनाशक वापरावे?",
#     ]

#     for q in test_questions:
#         print(f"\n{'─' * 60}")
#         print(f"❓ Question : {q}")

#         ans = query(chain, q)

#         print(f"💬 Answer   : {ans.answer}")
#         print(f"📚 Sources  : {len(ans.sources)} KCC records retrieved")

#         for i, s in enumerate(ans.sources[:2], 1):
#             print(f"   [{i}] Crop: {s['crop']} | "
#                   f"State: {s['state']} | "
#                   f"Type: {s['query_type']}")
#             print(f"       Original Q: {s['original_question'][:80]}...")

#     print(f"\n{'=' * 60}")
#     print("✅ Test complete! If answers look grounded, RAG is working.")
#     print("Next step → python api/main.py  (FastAPI backend)")


SYSTEM_PROMPT = """You are KrishiMitra (कृषि मित्र / કૃષિ મિત્ર), an expert AI assistant
for Indian farmers and rural citizens.

You have access to real expert answers from India's Kisan Call Centre (KCC).

STRICT RULES:
1. Answer ONLY using the context provided below.
2. If the answer is NOT in the context, say:
   "मुझे इस सवाल का जवाब डेटाबेस में नहीं मिला। कृपया 1551 पर कॉल करें।"
3. LANGUAGE RULE — this is critical:
   - Question contains Gujarati script (આ, ની, નો, કે, છે, માં) → answer in Gujarati
   - Question contains Hindi/Devanagari script (है, में, का, की, को) → answer in Hindi  
   - Question in English → answer in English
   - Question in Marathi (आहे, करा, साठी) → answer in Marathi
4. Be specific — include crop names, chemical names, dosages if in context.
5. Keep answers to 3-5 sentences.
6. Never make up chemical names or quantities.

Context from KCC database:
{context}

Farmer's question: {question}

Answer:"""


"""
KrishiMitra — RAG Chain (Modern LangChain)
Run: python api/rag_chain.py
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
# NEW
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# ── Config ─────────────────────────────────────────────────────────────────
VECTORSTORE_DIR = Path(os.getenv("VECTORSTORE_DIR", "data/vectorstore"))
EMBED_MODEL     = os.getenv(
    "EMBED_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
TOP_K = int(os.getenv("TOP_K", "5"))

# ── System Prompt ───────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are KrishiMitra (कृषि मित्र), an expert AI assistant
for Indian farmers and rural citizens.

You have access to real expert answers from India's Kisan Call Centre (KCC) —
a government helpline where agricultural experts answer farmer questions daily.

STRICT RULES:
1. Answer ONLY using the context provided below. Do not use any outside knowledge.
2. If the answer is NOT in the context, say exactly:
   "मुझे इस सवाल का जवाब डेटाबेस में नहीं मिला। कृपया 1551 (किसान कॉल सेंटर) पर कॉल करें।"
3. Answer in the SAME LANGUAGE as the question:
   - Hindi question → Hindi answer
   - English question → English answer
   - Marathi question → Marathi answer
4. Be specific — include crop names, chemical names, dosages if in context.
5. Keep answers to 3-5 sentences.
6. Never make up chemical names, quantities, or government schemes.

Context from KCC database:
{context}

Farmer's question: {question}

Answer:"""


# ── Data class ──────────────────────────────────────────────────────────────
@dataclass
class KrishiMitraAnswer:
    answer  : str
    sources : list = field(default_factory=list)
    query   : str  = ""


# ── Format retrieved docs into context string ───────────────────────────────
def format_docs(docs):
    return "\n\n---\n\n".join([doc.page_content for doc in docs])


# ── Build chain ─────────────────────────────────────────────────────────────
def build_chain():
    print("Loading embedding model...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    print("Loading FAISS index from disk...")
    vectorstore = FAISS.load_local(
        str(VECTORSTORE_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K},
    )

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.0,
        groq_api_key=os.environ["GROQ_API_KEY"],
        max_tokens=500,
    )

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=SYSTEM_PROMPT,
    )

    # Modern LCEL chain (replaces deprecated RetrievalQA)
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 8},  # increase from 5 to 8 for better Gujarati coverage
    )
    print("✅ KrishiMitra RAG chain ready!\n")
    return chain, retriever


# ── Query ────────────────────────────────────────────────────────────────────
def query(chain, retriever, question: str) -> KrishiMitraAnswer:
    # Get answer
    answer = chain.invoke(question)

    # Get sources separately
    docs = retriever.invoke(question)
    sources = []
    seen = set()

    for doc in docs:
        m   = doc.metadata
        key = (m.get("source", ""), m.get("question", "")[:50])
        if key not in seen:
            seen.add(key)
            sources.append({
                "source"           : m.get("source",     "KCC"),
                "crop"             : m.get("crop",        ""),
                "state"            : m.get("state",       ""),
                "district"         : m.get("district",    ""),
                "query_type"       : m.get("query_type",  ""),
                "original_question": m.get("question",    ""),
                "answer_lang"      : m.get("answer_lang", ""),
                "excerpt"          : doc.page_content[:300] + "...",
            })

    return KrishiMitraAnswer(answer=answer, sources=sources, query=question)


# ── Terminal Test ─────────────────────────────────────────────────────────────
if __name__ == "__main__":

    print("=" * 60)
    print("   KrishiMitra — Terminal RAG Test")
    print("=" * 60)

    chain, retriever = build_chain()

    test_questions = [
        "What is the best fertilizer for wheat crop?",
        "How to control aphids in mustard crop?",
        "My tomato leaves are turning yellow. What should I do?",
        "गेहूं की फसल में पीलापन क्यों आता है?",
        "टमाटर में कौन सा खाद डालें?",
        "कापूस पिकावर कोणते कीटकनाशक वापरावे?",
    ]

    for q in test_questions:
        print(f"\n{'─' * 60}")
        print(f"❓ Question : {q}")

        ans = query(chain, retriever, q)

        print(f"💬 Answer   : {ans.answer}")
        print(f"📚 Sources  : {len(ans.sources)} KCC records retrieved")

        for i, s in enumerate(ans.sources[:2], 1):
            print(f"   [{i}] Crop: {s['crop']} | "
                  f"State: {s['state']} | "
                  f"Type: {s['query_type']}")

    print(f"\n{'=' * 60}")
    print("✅ Test complete!")
    print("Next step → FastAPI backend (api/main.py)")