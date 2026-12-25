import json
from pathlib import Path
import joblib
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "reports" / "baseline_tfidf.joblib"
CORPUS_PATH = ROOT / "data" / "evidence_corpus" / "docs.jsonl"


def load_evidence(query: str, top_k: int = 2) -> list[dict]:
    if not CORPUS_PATH.exists():
        return []
    q_terms = {w.lower() for w in query.split() if len(w) > 3}
    docs = []
    with CORPUS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            doc = json.loads(line)
            hay = f"{doc.get('title', '')} {doc.get('text', '')}".lower()
            score = sum(1 for t in q_terms if t in hay)
            docs.append((score, doc))
    docs.sort(key=lambda x: x[0], reverse=True)
    return [d for s, d in docs[:top_k] if s > 0]


st.set_page_config(page_title="TrustNews-AI (MVP)", layout="centered")
st.title("TrustNews-AI — Baseline Prototype")
st.caption("Research prototype: predictions are not verified facts.")

model_path = Path(st.sidebar.text_input("Model path", str(DEFAULT_MODEL)))
threshold = st.sidebar.slider("Min confidence for label", 0.50, 0.95, 0.65, 0.05)

text = st.text_area("News text / claim", height=160)
uploaded_img = st.file_uploader("Optional image (Phase 3+)", type=["png", "jpg", "jpeg"])

if st.button("Analyze"):
    if not text.strip():
        st.warning("Please enter news text first.")
    elif not model_path.exists():
        st.error(f"Model not found at: {model_path}")
    else:
        model = joblib.load(model_path)
        probs = model.predict_proba([text])[0]
        max_p = float(np.max(probs))
        pred = str(model.classes_[int(np.argmax(probs))])

        evidence = load_evidence(text)
        if max_p < threshold and not evidence:
            st.warning("Insufficient evidence / Needs human review")
        else:
            st.info(f"Assessment: {pred}")

        st.write(f"Confidence (uncalibrated baseline): {max_p:.2f}")

        if uploaded_img is not None:
            st.image(uploaded_img, caption="Uploaded image (CLIP check pending Phase 3)", use_container_width=True)

        st.subheader("Evidence summary")
        if evidence:
            for item in evidence:
                st.markdown(f"- **{item.get('title', 'Source')}** ({item.get('date', 'n/a')}): {item.get('text', '')} — {item.get('url', '')}")
        else:
            st.caption("No matching local evidence in starter corpus yet (FAISS RAG coming in Phase 4).")
