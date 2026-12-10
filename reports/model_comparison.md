# Model Comparison

Both models are trained on the **same** TF-IDF features (unigrams + bigrams,
fit only on the training split) and evaluated on the **same** fixed,
stratified 75/25 train/test split (`random_state=42`, see `src/train.py`).

| Metric | Naive Bayes (baseline) | Logistic Regression (alternative) |
|---|---|---|
| Accuracy | 0.983 | 0.983 |
| Macro F1 | 0.984 | 0.984 |
| Test-set errors | 1 / 59 | 1 / 59 |

Exact numbers are regenerated into `reports/metrics.json` every time
`src/train.py` is run.

## Why they tie on this dataset

Both models made the **same single mistake** on the test set (see
`reports/error_analysis.md`, case 1). This is expected on a dataset this size
and this cleanly separated by vocabulary: the four categories use fairly
distinct terminology (hostel maintenance words vs. portal/login words vs.
certificate/fee words vs. exam/grade words), so a linear decision boundary
(Logistic Regression) and a Naive Bayes probability model land on nearly
the same decisions.

## Where they actually differ: confidence behaviour on hard inputs

The two models' *predictions* agree almost everywhere, but their
**probability estimates diverge** sharply on ambiguous/unseen text, which
matters a lot for the manual-review rule — and this is where we found a
genuine, somewhat counter-intuitive, practical difference:

- On the test-set error case, Naive Bayes assigns 0.599 confidence to its
  (wrong) answer, while Logistic Regression assigns only 0.498 — Naive Bayes
  is more "sure" of its mistake here.
- We initially expected Logistic Regression's probabilities to be the more
  trustworthy of the two (it does not carry Naive Bayes' conditional-
  independence assumption over words). In practice, on this feature set and
  dataset size, Logistic Regression's probabilities came out **more
  conservative across the board**, not just on hard cases: when we ran
  `src/train.py` with Logistic Regression as the serving model and
  re-executed the same stress test (`tests/stress_test_cases.py`) with the
  thresholds tuned for Naive Bayes, Logistic Regression routed 12 of 14
  stress-test cases to manual review — including several clear-cut requests
  like *"My laptop charger stopped working, can IT replace it?"* (confidence
  0.46). That defeats the purpose of automatic routing.
- Naive Bayes, by contrast, produces more sharply peaked probabilities on
  clear-cut requests (0.66–0.94 confidence) while still dropping to
  0.27–0.57 on the genuinely ambiguous/irrelevant cases — a better separation
  for a threshold-based rule, on this particular dataset.

This is a useful reminder that "better calibrated in theory" does not
automatically mean "better behaved for a specific downstream threshold rule"
on a small, templated dataset — it has to be checked empirically, which is
exactly what the stress test is for.

## Which model is served by default

`src/train.py` automatically picks the model with the higher macro F1 on the
test set as the "active" model (recorded in `models/active_model.json`); on
the tie seen here it prefers **Naive Bayes**, for the empirical reason above.
Both models remain available — the API accepts an optional `"model"` field
(`"naive_bayes_baseline"` or `"logistic_regression"`) to request the other
one explicitly, and the confidence thresholds would need separate tuning per
model if Logistic Regression were to be served instead.

## Practical recommendation

For this problem, at this dataset size, Naive Bayes is the more practical
default specifically *because* its confidence scores line up well with a
single pair of manual-review thresholds. Logistic Regression remains a
useful alternative to cross-check predictions with (the API supports
requesting it explicitly), and would likely become the stronger choice with
a larger, more lexically diverse training set and per-model threshold
tuning.
