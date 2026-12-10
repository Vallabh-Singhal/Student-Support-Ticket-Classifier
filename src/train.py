"""
Train and evaluate the student-support-request router.

- Baseline classifier : Multinomial Naive Bayes over TF-IDF features
- Alternative classifier : Logistic Regression over the same TF-IDF features

Both expose predict_proba, which is what the confidence-based manual-review
rule in src/router.py relies on.

Run:
    python src/train.py
"""

import json
import os
import sys

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

sys.path.insert(0, os.path.dirname(__file__))
from preprocess import clean_text  # noqa: E402

RANDOM_STATE = 42
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "support_requests.csv")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
REPORTS_DIR = os.path.join(os.path.dirname(__file__), "..", "reports")
LABELS = ["academics", "hostel", "technical_support", "administration"]


def load_data():
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["label"])
    df["text"] = df["text"].fillna("")
    df["clean_text"] = df["text"].apply(clean_text)
    # Drop rows that are empty after cleaning (e.g. the "" hard case) —
    # they carry no signal for a text classifier and would just inject noise.
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)
    return df


def plot_confusion_matrix(cm, labels, out_path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate(name, model, vectorizer, X_test_text, y_test, X_test_vec):
    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    cm = confusion_matrix(y_test, y_pred, labels=LABELS)
    report = classification_report(y_test, y_pred, labels=LABELS, zero_division=0)

    print(f"\n=== {name} ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Macro F1 : {macro_f1:.4f}")
    print(report)
    print("Confusion matrix (rows=true, cols=pred), label order:", LABELS)
    print(cm)

    cm_path = os.path.join(REPORTS_DIR, f"confusion_matrix_{name}.png")
    plot_confusion_matrix(cm, LABELS, cm_path, f"Confusion Matrix - {name}")

    # Collect misclassified examples for the error-analysis writeup
    errors = []
    probs = model.predict_proba(X_test_vec)
    for text, true_label, pred_label, prob_row in zip(X_test_text, y_test, y_pred, probs):
        if true_label != pred_label:
            confidence = max(prob_row)
            errors.append({
                "text": text,
                "true_label": true_label,
                "predicted_label": pred_label,
                "confidence": round(float(confidence), 3),
            })

    return {
        "name": name,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "errors": errors,
    }


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    df = load_data()
    X = df["clean_text"].values
    y = df["label"].values
    raw_text = df["text"].values

    # Fixed stratified split -> same split every run, class proportions preserved,
    # and the split is done once up front so test data never touches training.
    X_train, X_test, y_train, y_test, raw_train, raw_test = train_test_split(
        X, y, raw_text, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.9,
        sublinear_tf=True,
    )
    X_train_vec = vectorizer.fit_transform(X_train)   # fit ONLY on train
    X_test_vec = vectorizer.transform(X_test)          # test never seen during fit

    results = {}

    # --- Baseline: Multinomial Naive Bayes ---------------------------------
    nb = MultinomialNB(alpha=0.3)
    nb.fit(X_train_vec, y_train)
    results["naive_bayes_baseline"] = evaluate(
        "naive_bayes_baseline", nb, vectorizer, raw_test, y_test, X_test_vec
    )
    joblib.dump(nb, os.path.join(MODELS_DIR, "naive_bayes_baseline.joblib"))

    # --- Alternative: Logistic Regression -----------------------------------
    lr = LogisticRegression(max_iter=1000, C=5.0, random_state=RANDOM_STATE)
    lr.fit(X_train_vec, y_train)
    results["logistic_regression"] = evaluate(
        "logistic_regression", lr, vectorizer, raw_test, y_test, X_test_vec
    )
    joblib.dump(lr, os.path.join(MODELS_DIR, "logistic_regression.joblib"))

    joblib.dump(vectorizer, os.path.join(MODELS_DIR, "vectorizer.joblib"))
    with open(os.path.join(MODELS_DIR, "labels.json"), "w") as f:
        json.dump(LABELS, f)

    # Pick the better model (by macro F1) as the one the app serves by default.
    # On a tie, prefer naive_bayes_baseline: empirically (see
    # reports/model_comparison.md) its confidence scores line up better with
    # the tuned manual-review thresholds on the stress-test set -- Logistic
    # Regression's probabilities are more conservative/less peaked here and
    # end up flagging most inputs for manual review, which defeats the point
    # of automatic routing.
    tie_break_rank = {"naive_bayes_baseline": 1, "logistic_regression": 0}
    best_name = max(
        results,
        key=lambda k: (results[k]["macro_f1"], tie_break_rank.get(k, 0)),
    )
    with open(os.path.join(MODELS_DIR, "active_model.json"), "w") as f:
        json.dump({"active_model": best_name}, f)
    print(f"\nActive (serving) model selected by macro F1: {best_name}")

    # Dump a JSON metrics summary (without raw error texts duplicated at top level)
    summary = {
        k: {
            "accuracy": v["accuracy"],
            "macro_f1": v["macro_f1"],
            "confusion_matrix": v["confusion_matrix"],
            "n_errors_on_test_set": len(v["errors"]),
        }
        for k, v in results.items()
    }
    summary["label_order"] = LABELS
    summary["test_set_size"] = len(y_test)
    summary["train_set_size"] = len(y_train)
    summary["active_model"] = best_name
    with open(os.path.join(REPORTS_DIR, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Dump full error lists separately (used for the manual error-analysis writeup)
    with open(os.path.join(REPORTS_DIR, "errors.json"), "w") as f:
        json.dump({k: v["errors"] for k, v in results.items()}, f, indent=2)

    print("\nSaved models to", MODELS_DIR)
    print("Saved reports to", REPORTS_DIR)


if __name__ == "__main__":
    main()
