# backend/main.py

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any
import numpy as np
import faiss
import ollama
from datetime import datetime
import logging

# -------------------------------
# Logging setup (helps debugging)
# -------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# -------------------------------
# Configuration
# -------------------------------
EMBEDDING_MODEL = "mxbai-embed-large:latest"   # your chosen model
OLLAMA_HOST = "http://localhost:11434"         # default Ollama address

# -------------------------------
# Lifespan (modern startup/shutdown)
# -------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info(f"Starting up - checking Ollama embedding model: {EMBEDDING_MODEL}")
    try:
        test_resp = ollama.embeddings(
            model=EMBEDDING_MODEL,
            prompt="health check sentence",
            options={"keep_alive": "5m"}   # keep model warm a bit
        )
        dim = len(test_resp['embedding'])
        logger.info(f"Ollama embedding test successful → dimension = {dim}")
    except Exception as e:
        logger.error(f"Ollama connection/embedding test FAILED: {str(e)}")
        logger.error(" → Make sure 'ollama serve' is running and model is pulled")

    yield

    # Shutdown (optional cleanup)
    logger.info("Shutting down FAISS + Ollama backend")
    # You could add index save here if you implement persistence later

# -------------------------------
# FastAPI app
# -------------------------------
app = FastAPI(
    title="FAISS + Ollama mxbai-embed-large – Systematic Review Semantic Search",
    description="Semantic similarity between PROSPERO protocol and PubMed abstracts using Ollama embeddings + FAISS",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],           # tighten in production!
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Globals (in-memory for now – no persistence)
faiss_index: faiss.Index = None
stored_texts: List[str] = []
stored_metadata: List[Dict] = []

# -------------------------------
# Models
# -------------------------------
class IndexRequest(BaseModel):
    texts: List[str]
    metadata: List[Dict[str, Any]]

class SimilarityRequest(BaseModel):
    protocol_text: str
    paper_texts: List[str]
    metadata: List[Dict[str, Any]]

# -------------------------------
# Helper – get single embedding from Ollama
# -------------------------------
def get_embedding(text: str) -> np.ndarray:
    try:
        resp = ollama.embeddings(
            model=EMBEDDING_MODEL,
            prompt=text.strip(),
            options={"keep_alive": "10m"}
        )
        vec = np.array(resp['embedding'], dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm  # normalize → cosine similarity = dot product
        else:
            logger.warning("Zero vector embedding received")
        return vec
    except Exception as e:
        logger.error(f"Embedding failed for text (first 50 chars): {text[:50]}...")
        raise RuntimeError(f"Ollama embedding error: {str(e)}")

# -------------------------------
# Health check
# -------------------------------
@app.get("/health")
def health_check():
    try:
        test = ollama.embeddings(model=EMBEDDING_MODEL, prompt="health")
        dim = len(test['embedding'])
        index_status = {
            "exists": faiss_index is not None,
            "documents": faiss_index.ntotal if faiss_index else 0
        }
        return {
            "status": "healthy",
            "ollama_model": EMBEDDING_MODEL,
            "embedding_dimension": dim,
            "faiss_index": index_status,
            "server_time": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Ollama unavailable: {str(e)}")

# -------------------------------
# Create FAISS index from paper texts
# -------------------------------
@app.post("/create_index")
def create_index(request: IndexRequest):
    global faiss_index, stored_texts, stored_metadata

    if not request.texts:
        raise HTTPException(400, "No texts provided")

    n_docs = len(request.texts)
    logger.info(f"Creating FAISS index with {n_docs} documents using {EMBEDDING_MODEL}")

    try:
        embeddings_list = []
        for i, text in enumerate(request.texts):
            if i % 5 == 0 and i > 0:
                logger.info(f"  Embedded {i}/{n_docs} documents...")
            emb = get_embedding(text)
            embeddings_list.append(emb)

        embeddings = np.vstack(embeddings_list)

        dim = embeddings.shape[1]
        faiss_index = faiss.IndexFlatIP(dim)           # Inner Product → cosine on normalized vecs
        faiss_index.add(embeddings.astype(np.float32))

        stored_texts = request.texts
        stored_metadata = request.metadata

        logger.info(f"Index created successfully – {faiss_index.ntotal} vectors, dim={dim}")

        return {
            "status": "success",
            "message": f"FAISS index created with {n_docs} documents",
            "dimension": dim,
            "model": EMBEDDING_MODEL
        }

    except Exception as e:
        logger.exception("Index creation failed")
        raise HTTPException(500, f"Failed to create index: {str(e)}")

# -------------------------------
# Batch similarity: protocol vs all papers
# -------------------------------
@app.post("/batch_similarity")
def batch_similarity(request: SimilarityRequest):
    global faiss_index

    if faiss_index is None:
        raise HTTPException(400, "No FAISS index exists. Call /create_index first.")

    n_papers = len(request.paper_texts)
    if n_papers == 0:
        raise HTTPException(400, "No paper texts provided")

    logger.info(f"Computing batch similarity – protocol vs {n_papers} papers")

    try:
        # 1. Embed protocol
        protocol_vec = get_embedding(request.protocol_text)
        protocol_vec = protocol_vec.reshape(1, -1)

        # 2. Embed papers
        paper_embeddings = []
        for i, text in enumerate(request.paper_texts):
            if i % 5 == 0 and i > 0:
                logger.info(f"  Embedded paper {i+1}/{n_papers}...")
            paper_embeddings.append(get_embedding(text))

        paper_embeddings = np.vstack(paper_embeddings)

        # 3. Compute cosine similarities (dot product since normalized)
        similarities = np.dot(paper_embeddings, protocol_vec.T).flatten()

        # 4. Build results
        results = []
        for idx, raw_sim in enumerate(similarities):
            # Rough mapping to more intuitive 0–1 range (not strictly necessary)
            norm_sim = float((raw_sim + 1) / 2)

            confidence = "Low"
            if norm_sim >= 0.70:
                confidence = "Very High"
            elif norm_sim >= 0.60:
                confidence = "High"
            elif norm_sim >= 0.45:
                confidence = "Medium"

            results.append({
                "index": idx,
                "raw_cosine_similarity": round(float(raw_sim), 4),
                "normalized_score": round(norm_sim, 4),
                "confidence": confidence,
                "metadata": request.metadata[idx] if idx < len(request.metadata) else {}
            })

        # Sort descending by similarity
        results.sort(key=lambda x: x["raw_cosine_similarity"], reverse=True)

        return {
            "status": "success",
            "papers_processed": n_papers,
            "results": results[:50]  # limit response size – adjust if needed
        }

    except Exception as e:
        logger.exception("Batch similarity failed")
        raise HTTPException(500, f"Similarity calculation failed: {str(e)}")
class ProtocolExtractRequest(BaseModel):
    protocol_text: str

@app.post("/extract_protocol")
def extract_protocol(request: ProtocolExtractRequest):
    """
    Use gemma3:1b to extract title + generate proper PubMed search strategy from PROSPERO text
    """
    protocol_text = request.protocol_text.strip()
    if not protocol_text:
        raise HTTPException(400, "No protocol text provided")

    logger.info(f"Extracting protocol – text length: {len(protocol_text)} chars")

    try:
        # The same prompt style you had in the original React code
        prompt = f"""Extract key elements from this systematic review protocol and create a clean PubMed search strategy.
Focus on PICO elements if present.

Protocol text:
{protocol_text[:8000]}  # truncate if too long for gemma 1B

Answer in this exact format (no extra text, no markdown):

TITLE: [title of the review]
POPULATION: [population/patients]
INTERVENTION: [intervention/treatment]
COMPARATOR: [comparator/control]
OUTCOMES: [primary outcomes]
STUDY_DESIGN: [e.g. RCT, cohort, etc]
PUBMED_SEARCH:
(full valid PubMed syntax here with proper field tags [Mesh], [tiab], [pt], etc)
Use AND/OR/NOT and parentheses correctly.
Prefer MeSH terms when possible.
Exclude animal-only studies.

Return ONLY the formatted block above — nothing else."""

        # Call gemma3:1b
        response = ollama.generate(
            model="gemma3:1b",
            prompt=prompt,
            options={
                "temperature": 0.2,
                "num_predict": 800,
                "top_p": 0.9
            }
        )

        generated_text = response['response'].strip()

        # Very basic parsing (you can improve this later)
        lines = generated_text.split('\n')
        result = {}
        current_key = None

        for line in lines:
            line = line.strip()
            if line.endswith(':'):
                current_key = line[:-1].strip().upper()
                result[current_key] = ""
            elif current_key and line:
                result[current_key] += line + " "

        # Clean up
        result = {k: v.strip() for k, v in result.items()}

        # Fallback if parsing failed badly
        if "PUBMED_SEARCH" not in result or len(result["PUBMED_SEARCH"]) < 20:
            result["PUBMED_SEARCH"] = '("treatment"[tiab] OR "intervention"[tiab]) AND ("randomized"[tiab] OR "RCT"[tiab])'

        logger.info("Protocol extraction completed")

        return {
            "title": result.get("TITLE", "Untitled Review"),
            "population": result.get("POPULATION", "Not extracted"),
            "intervention": result.get("INTERVENTION", "Not extracted"),
            "comparator": result.get("COMPARATOR", "Not extracted"),
            "outcomes": result.get("OUTCOMES", "Not extracted"),
            "study_design": result.get("STUDY_DESIGN", "Not extracted"),
            "search_strategy": result.get("PUBMED_SEARCH", "").strip(),
            "raw_response": generated_text,  # for debugging
            "status": "generated"
        }

    except Exception as e:
        logger.exception("Protocol extraction failed")
        raise HTTPException(500, f"LLM generation failed: {str(e)}")
# -------------------------------
# Run (development style)
# -------------------------------
if __name__ == "__main__":
    import uvicorn
    # Use string reference so reload works correctly
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )