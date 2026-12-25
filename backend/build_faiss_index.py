import json
from pathlib import Path
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
DOCS_PATH = ROOT / "data" / "evidence_corpus" / "docs.jsonl"
OUT_DIR = ROOT / "data" / "faiss_index"
OUT_DIR.mkdir(parents=True, exist_ok=True)

docs = []
with DOCS_PATH.open("r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            docs.append(json.loads(line))

if not docs:
    raise ValueError(f"No documents found in {DOCS_PATH}")

texts = [f"{d.get('title', '')}. {d.get('text', '')}".strip() for d in docs]

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
emb = np.asarray(emb, dtype="float32")

index = faiss.IndexFlatIP(emb.shape[1])
index.add(emb)

faiss.write_index(index, str(OUT_DIR / "evidence.index"))
(OUT_DIR / "docs_meta.json").write_text(
    json.dumps(docs, ensure_ascii=False, indent=2),
    encoding="utf-8"
)
print(f"Indexed {len(docs)} documents -> {OUT_DIR}")
