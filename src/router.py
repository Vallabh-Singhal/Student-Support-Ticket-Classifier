"""
Core inference + manual-review routing logic.

Confidence rule (documented)
-----------------------------
Both trained models expose predict_proba(). We take:

    confidence = max(predict_proba(x))          # probability of the top class
    margin     = top_prob - second_highest_prob  # how clearly it beats the runner-up

A request is routed to MANUAL REVIEW if either:
  1. confidence < CONFIDENCE_THRESHOLD (default 0.65), OR
  2. margin < MARGIN_THRESHOLD (default 0.15)  -- i.e. the top two categories
     are nearly tied, even if the top probability alone looks OK.

Rule (1) catches genuinely unclear / out-of-scope / near-empty text, where the
model is not confident about any category. Rule (2) catches cross-category
tickets (e.g. "hostel wifi is down") where the model is fairly confident but
two categories are both plausible and an automatic routing decision is risky.
Both thresholds were chosen by inspecting the probability distribution on the
held-out test set and the ambiguous stress-test set (see reports/) so that
genuinely wrong/ambiguous predictions get flagged without flagging the large
majority of clear-cut requests.
"""

import json
import os

import joblib

from preprocess import clean_text

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

CONFIDENCE_THRESHOLD = 0.65
MARGIN_THRESHOLD = 0.15

CATEGORY_DESCRIPTIONS = {
    "academics": "Exams, grades, courses, attendance, registration, transcripts.",
    "hostel": "Hostel rooms, maintenance, mess/food, roommate and facility issues.",
    "technical_support": "Portal/LMS/wifi/app/login/technical errors.",
    "administration": "Certificates, fees, refunds, official documents, general admin.",
}


class SupportRouter:
    def __init__(self, model_name: str = None):
        with open(os.path.join(MODELS_DIR, "labels.json")) as f:
            self.labels = json.load(f)

        if model_name is None:
            with open(os.path.join(MODELS_DIR, "active_model.json")) as f:
                model_name = json.load(f)["active_model"]
        self.model_name = model_name

        self.vectorizer = joblib.load(os.path.join(MODELS_DIR, "vectorizer.joblib"))
        self.model = joblib.load(os.path.join(MODELS_DIR, f"{model_name}.joblib"))

    def predict(self, text: str) -> dict:
        cleaned = clean_text(text)
        if not cleaned:
            return {
                "input_text": text,
                "predicted_category": None,
                "confidence": 0.0,
                "margin": 0.0,
                "manual_review_required": True,
                "review_reason": "Empty or non-text input after cleaning.",
                "all_scores": {},
                "model_used": self.model_name,
            }

        vec = self.vectorizer.transform([cleaned])
        probs = self.model.predict_proba(vec)[0]
        class_probs = dict(zip(self.model.classes_, probs))
        ranked = sorted(class_probs.items(), key=lambda kv: kv[1], reverse=True)

        top_label, top_prob = ranked[0]
        second_prob = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = top_prob - second_prob

        manual_review = False
        reasons = []
        if top_prob < CONFIDENCE_THRESHOLD:
            manual_review = True
            reasons.append(f"top confidence {top_prob:.2f} < threshold {CONFIDENCE_THRESHOLD}")
        if margin < MARGIN_THRESHOLD:
            manual_review = True
            reasons.append(f"margin {margin:.2f} < threshold {MARGIN_THRESHOLD} "
                            f"(top two categories nearly tied)")

        return {
            "input_text": text,
            "predicted_category": top_label,
            "confidence": round(float(top_prob), 3),
            "margin": round(float(margin), 3),
            "manual_review_required": manual_review,
            "review_reason": "; ".join(reasons) if reasons else None,
            "all_scores": {k: round(float(v), 3) for k, v in class_probs.items()},
            "model_used": self.model_name,
        }


if __name__ == "__main__":
    router = SupportRouter()
    samples = [
        "My hostel room fan has been broken for a week, please send maintenance.",
        "I can't log into the exam portal, it keeps showing an error.",
        "What's the weather like today?",
    ]
    for s in samples:
        print(json.dumps(router.predict(s), indent=2))
