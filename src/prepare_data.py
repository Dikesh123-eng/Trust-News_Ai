import json
from pathlib import Path
import pandas as pd


def main():
    rows = [
        {"text": "Government launches new digital health ID portal for citizens.", "label": "reliable", "lang": "en"},
        {"text": "Viral post claims drinking warm salt water cures all viral fevers overnight.", "label": "misleading", "lang": "en"},
        {"text": "Election commission announces polling schedule for upcoming phase.", "label": "reliable", "lang": "en"},
        {"text": "Forwarded message says ATMs will remain shut for two weeks without notice.", "label": "misleading", "lang": "en"},
        {"text": "Nayi yojana ke tahat scholarship form ki antim tithi badhai gayi.", "label": "reliable", "lang": "hi"},
        {"text": "Social media clip claims moon will disappear for three days next month.", "label": "misleading", "lang": "en"},
        {"text": "Ministry of Education releases updated academic calendar for universities.", "label": "reliable", "lang": "en"},
        {"text": "Rumored WhatsApp audio claims free fuel coupons are valid at all pumps today.", "label": "misleading", "lang": "en"},
    ]

    base = Path(__file__).resolve().parent.parent
    out_dir = base / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(rows)
    df.iloc[:5].to_csv(out_dir / "train.csv", index=False)
    df.iloc[5:7].to_csv(out_dir / "val.csv", index=False)
    df.iloc[7:].to_csv(out_dir / "test.csv", index=False)

    ev_dir = base / "data" / "evidence_corpus"
    ev_dir.mkdir(parents=True, exist_ok=True)
    docs = [
        {
            "id": "doc1",
            "title": "Health Portal Advisory",
            "date": "2026-01-10",
            "url": "https://example.org/health",
            "text": "Official health advisories state no single home remedy cures viral infections.",
        },
        {
            "id": "doc2",
            "title": "Banking Rumor Check",
            "date": "2026-02-02",
            "url": "https://example.org/atm",
            "text": "No nationwide ATM closure has been announced.",
        },
    ]
    with (ev_dir / "docs.jsonl").open("w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc) + "\n")

    print(f"Saved dataset splits and evidence corpus under {base}")


if __name__ == "__main__":
    main()
