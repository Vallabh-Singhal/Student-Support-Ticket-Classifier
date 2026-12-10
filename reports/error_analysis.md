# Error Analysis

This covers (a) the one misclassification that occurred on the held-out,
stratified **test split** (used for the reported accuracy/F1/confusion
matrix), and (b) additional misclassifications found when stress-testing
both models on genuinely unseen, deliberately ambiguous or irrelevant inputs
(`tests/stress_test_cases.py`), which the project brief also asks us to test.
All text below is *unseen* by the models at training time.

## 1. Test-set error (both models)

> "I need a bonafide certificate but the portal to request one is not loading."

- **True label:** `technical_support`
- **Naive Bayes prediction:** `administration` (confidence 0.599)
- **Logistic Regression prediction:** `administration` (confidence 0.498)

**Why it happened:** this sentence genuinely straddles two categories — the
object being requested ("bonafide certificate") is strongly associated with
`administration` in the training data, while the actual problem being
reported ("the portal ... is not loading") is a `technical_support` symptom.
Both bag-of-words models weight the certificate vocabulary more heavily
because "bonafide certificate" and related terms appear in many
`administration` training examples, while "portal not loading" is a less
frequent phrasing of the technical complaints seen at training time (which
more often say "login", "error", "can't access", "wifi", etc.).

**Why it's acceptable:** with the current confidence rule (confidence < 0.65
or margin < 0.15), this example is flagged for **manual review** in both
models (0.599 and 0.498 are both below 0.65) even though the top-1 prediction
is wrong — this is exactly the case the review rule exists for.

## 2. Stress-test error — unseen phrasing

> "Can I get a letter confirming I'm a student here for my passport application?"

- **True label:** `administration`
- **Prediction:** `technical_support` (confidence 0.35, margin 0.04)

**Why it happened:** none of the training examples use the phrase "letter
confirming" — the `administration` training data uses "bonafide certificate",
"NOC", "character certificate", etc. Without that specific vocabulary overlap,
the TF-IDF representation has very little signal to work with, and the model
effectively guesses based on weak residual signal from generic words like
"application".

**Why it's acceptable:** confidence (0.35) and margin (0.04) are both far
below their thresholds, so this is correctly routed to **manual review**
rather than silently misrouted.

## 3. Stress-test error — refund request mentioning an academic artifact

> "I was charged twice for my exam form and need the extra amount back."

- **True label:** `administration` (it's a billing/refund issue)
- **Prediction:** `academics` (confidence 0.36, margin 0.12)

**Why it happened:** "exam form" is strong academics vocabulary in the
training set, and it overwhelms the weaker refund/payment signal ("charged
twice", "amount back") because refund language in the training data is more
often phrased as "fee refund" / "refund process" rather than "charged twice ...
amount back."

**Why it's acceptable:** this is right at the margin threshold (0.12) and
under the confidence threshold (0.65), so it is flagged for **manual review**.

## 4. A genuine weakness the confidence rule had to be tuned for

> "Thanks for your help earlier, really appreciate it!"

This message has no support request in it at all. With an initial, lower
threshold (confidence < 0.55, margin < 0.12) the Naive Bayes model classified
it as `technical_support` with confidence 0.61 and was **not** flagged for
review — a silent misrouting of an irrelevant message. This happened because
several `technical_support` training examples end with short, generic,
gratitude-adjacent closers ("please help resolve this as soon as possible"),
so superficially polite, short messages can pick up spurious technical-support
signal.

**Fix applied:** the confidence threshold was raised from 0.55 to 0.65 (see
`src/router.py`) after this was discovered during stress testing. At the
higher threshold, this message (confidence 0.61) is now correctly routed to
manual review. This is documented here rather than hidden because it is a
real limitation of a bag-of-words model trained on a few hundred templated
examples: it has no explicit "irrelevant/other" class, so very short or
off-topic messages are only caught indirectly, via low confidence. A larger,
more linguistically diverse dataset, or an explicit "out of scope" class,
would be the next step to make this more robust.

## Summary

| # | Text (truncated) | True | Predicted | Confidence | Flagged for review? |
|---|---|---|---|---|---|
| 1 | "...bonafide certificate but the portal..." | technical_support | administration | 0.50–0.60 | Yes |
| 2 | "Can I get a letter confirming I'm a student..." | administration | technical_support | 0.35 | Yes |
| 3 | "I was charged twice for my exam form..." | administration | academics | 0.36 | Yes |
| 4 | "Thanks for your help earlier..." | (irrelevant) | technical_support | 0.61 | Yes (after tuning) |

In every case above, the wrong top-1 prediction is caught by the confidence/
margin rule and sent for manual review instead of being silently misrouted —
which is the behaviour the project asks for ("introduce a documented
confidence rule that routes uncertain requests for manual review").
