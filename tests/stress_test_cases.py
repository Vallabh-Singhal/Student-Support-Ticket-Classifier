"""
Genuinely unseen inputs (none of these strings appear in data/support_requests.csv)
used for two purposes:

1. Qualitative error analysis — some of these are wrongly classified, and we
   explain WHY in reports/error_analysis.md.
2. Validating the manual-review confidence rule on ambiguous / irrelevant text,
   as required by the "Uncertain predictions" project requirement.

Run:
    python tests/stress_test_cases.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from router import SupportRouter  # noqa: E402

CASES = [
    # (text, expected_category_or_None, note)
    ("My laptop charger stopped working, can IT replace it?", "technical_support",
     "Clear-cut technical issue phrased differently from training examples."),
    ("I need my hostel seat cancelled and the deposit refunded.", None,
     "Genuinely cross-category: hostel (seat) + administration (refund)."),
    ("The professor hasn't uploaded grades for the midterm yet.", "academics",
     "Clear-cut academics issue, different phrasing."),
    ("Who do I email for a transcript if I already graduated?", "academics",
     "Borderline academics vs administration (transcripts could be either)."),
    ("My hostel wifi router seems dead, no internet in the whole wing.", None,
     "Cross-category: hostel infrastructure + technical/wifi."),
    ("ugh this day", None, "Irrelevant / no actionable content."),
    ("Thanks for your help earlier, really appreciate it!", None,
     "Irrelevant to any support category (gratitude, no request)."),
    ("Can I get a letter confirming I'm a student here for my passport application?", "administration",
     "Clear-cut administration request, unseen phrasing."),
    ("The AC in my room has been leaking water onto the floor for 3 days.", "hostel",
     "Clear-cut hostel maintenance issue, unseen phrasing."),
    ("My code submission on the grading system shows a server error 500.", "technical_support",
     "Technical error, but mentions 'grading' which could pull toward academics."),
    ("I want to drop out of college, who do I talk to?", None,
     "Serious/ambiguous — spans academics and administration, should likely be reviewed by a human regardless of model confidence."),
    ("12345", None, "Meaningless input / no text signal."),
    ("asdasdasd", None, "Meaningless input / no text signal."),
    ("My friend said the mess timings changed, is that true?", "hostel",
     "Hostel-adjacent but phrased as a rumor/question rather than a complaint."),
    ("The result portal shows my backlog as cleared but the certificate office says otherwise.", "academics",
     "Mentions 'portal' (technical) and 'certificate office' (administration) while the core issue is academic (backlog status)."),
    ("I was charged twice for my exam form and need the extra amount back.", "administration",
     "Core issue is a refund (administration) but 'exam form' pulls toward academics."),
    ("Need someone to look at the short-circuit near the hostel washroom switchboard, it's a safety risk.", "hostel",
     "Clear-cut hostel safety/maintenance issue, unseen phrasing and urgency framing."),
]


def main():
    router = SupportRouter()
    rows = []
    for text, expected, note in CASES:
        result = router.predict(text)
        correct = (expected is None) or (result["predicted_category"] == expected)
        rows.append({
            "text": text,
            "expected": expected,
            "predicted": result["predicted_category"],
            "confidence": result["confidence"],
            "margin": result["margin"],
            "manual_review": result["manual_review_required"],
            "reason": result["review_reason"],
            "matches_expectation": correct,
            "note": note,
        })
        flag = "REVIEW" if result["manual_review_required"] else "auto"
        match = "OK" if correct else "MISMATCH"
        print(f"[{flag:6}] [{match:8}] pred={result['predicted_category']:<18} "
              f"conf={result['confidence']:.2f} margin={result['margin']:.2f}  '{text}'")
    return rows


if __name__ == "__main__":
    main()
