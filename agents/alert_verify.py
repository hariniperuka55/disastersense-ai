"""
Alert & Verify agent: is a citizen report real or fake?
Run from the project folder:  python -m agents.alert_verify
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

DATA = Path(__file__).parent.parent / "data" / "simulated"
MODEL_FILE = Path(__file__).parent / "alert_model.joblib"

# ---- Assumptions (explain these in your report) ----
TEXT_WEIGHT = 0.6        # how much we trust the message wording
SOURCE_WEIGHT = 0.4      # how much we trust who sent it
VERIFIED_ABOVE = 0.7
FAKE_BELOW = 0.4


def train_text_model():
    df = pd.read_csv(DATA / "reports.csv", encoding="utf-8-sig")
    train, test = train_test_split(df, test_size=0.25, random_state=42, stratify=df["is_real"])

    # char_wb = looks at pieces of characters, so it works for English, Telugu and Hindi
    model = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)),
        LogisticRegression(max_iter=1000),
    )
    model.fit(train["text"], train["is_real"])
    joblib.dump(model, MODEL_FILE)
    return model, test


def verify_report(model, text, source_trust):
    """Returns (score, verdict). Score is 0 (fake) to 1 (real)."""
    text_prob = model.predict_proba([text])[0][1]
    score = TEXT_WEIGHT * text_prob + SOURCE_WEIGHT * source_trust
    if score >= VERIFIED_ABOVE:
        verdict = "Verified"
    elif score < FAKE_BELOW:
        verdict = "Likely fake"
    else:
        verdict = "Needs review"
    return round(score, 2), verdict


if __name__ == "__main__":
    model, test = train_text_model()

    # 1) How well does it do on reports it has not seen?
    results = [verify_report(model, r.text, r.source_trust)[1] for r in test.itertuples()]
    predicted_real = [v == "Verified" for v in results]
    print("Test accuracy (Verified vs not):",
          round(accuracy_score(test["is_real"].astype(bool), predicted_real), 3))
    print("Test reports:", len(test), "| 'Needs review':", results.count("Needs review"))

    # 2) Try brand-new messages that were NOT in the training data
    print("\nTry new messages:")
    samples = [
        ("Water has reached our street in Uppal, children stuck, need boat", 0.9),
        ("Forward this: the river will swallow the whole city by midnight", 0.2),
        ("ఉప్పల్ లో రోడ్డు మీద నీరు నిలిచింది, సహాయం చేయండి", 0.85),
        ("बाढ़ का पानी हमारे मोहल्ले में आ गया है, कृपया मदद करें", 0.8),
        ("Flood in my area", 0.5),
    ]
    for text, trust in samples:
        score, verdict = verify_report(model, text, trust)
        print(f"  {verdict:13} score={score}  trust={trust}  | {text}")