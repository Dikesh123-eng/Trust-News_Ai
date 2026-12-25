import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline


def main():
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data" / "processed"
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "val.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    pipe.fit(train_df["text"], train_df["label"])

    val_preds = pipe.predict(val_df["text"])
    test_preds = pipe.predict(test_df["text"])

    metrics = {
        "val_accuracy": float(accuracy_score(val_df["label"], val_preds)),
        "val_macro_f1": float(f1_score(val_df["label"], val_preds, average="macro", zero_division=0)),
        "test_accuracy": float(accuracy_score(test_df["label"], test_preds)),
        "test_macro_f1": float(f1_score(test_df["label"], test_preds, average="macro", zero_division=0)),
        "val_report": classification_report(val_df["label"], val_preds, zero_division=0),
        "test_report": classification_report(test_df["label"], test_preds, zero_division=0),
    }

    model_path = reports_dir / "baseline_tfidf.joblib"
    joblib.dump(pipe, model_path)

    metrics_path = reports_dir / "baseline_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Saved model: {model_path}")
    print(f"Val Macro-F1: {metrics['val_macro_f1']:.4f} | Test Macro-F1: {metrics['test_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
