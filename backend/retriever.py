import json
from pathlib import Path
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = ROOT / "data" / "faiss_index"
INDEX_PATH = INDEX_DIR / "evidence.index"
META_PATH = INDEX_DIR / "docs_meta.json"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class FaissRetriever:
    def __init__(self):
        self.model = None
        self.index = None
        self.docs = []
        self.ready = False

    def load(self):
        if not INDEX_PATH.exists() or not META_PATH.exists():
            self.ready = False
            return False
        self.model = SentenceTransformer(MODEL_NAME)
        self.index = faiss.read_index(str(INDEX_PATH))
        self.docs = json.loads(META_PATH.read_text(encoding="utf-8"))
        self.ready = True
        return True

    def search(self, query: str, top_k: int = 3):
        if not self.ready:
            return []
        q_emb = self.model.encode([query], normalize_embeddings=True)
        q_emb = np.asarray(q_emb, dtype="float32")
        scores, indices = self.index.search(q_emb, min(top_k, len(self.docs)))
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            doc = self.docs[idx].copy()
            doc["score"] = round(float(score), 4)
            results.append(doc)
        return results


retriever = FaissRetriever()
