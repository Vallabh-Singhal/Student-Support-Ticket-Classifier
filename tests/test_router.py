"""
Automated tests.

Run:
    pytest -q

Requires models to already be trained (`python src/train.py`), since these
tests load the saved model artifacts rather than retraining from scratch.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from preprocess import clean_text  # noqa: E402
from router import SupportRouter  # noqa: E402


@pytest.fixture(scope="module")
def router():
    return SupportRouter()


def test_clean_text_lowercases_and_strips_punctuation():
    assert clean_text("Hello, World!!!") == "hello world"


def test_clean_text_removes_urls_and_emails():
    cleaned = clean_text("Visit http://example.com or email me@example.com please")
    assert "http" not in cleaned
    assert "@" not in cleaned


def test_clean_text_handles_empty_and_none():
    assert clean_text("") == ""
    assert clean_text(None) == ""
    assert clean_text("   ") == ""


def test_predict_returns_expected_keys(router):
    result = router.predict("My hostel room fan is broken, please fix it.")
    for key in ("input_text", "predicted_category", "confidence", "margin",
                "manual_review_required", "review_reason", "all_scores", "model_used"):
        assert key in result


def test_predict_confident_hostel_case(router):
    result = router.predict("My hostel room fan is broken, please send someone to fix it.")
    assert result["predicted_category"] == "hostel"
    assert result["manual_review_required"] is False


def test_predict_confident_technical_case(router):
    result = router.predict("I can't log into the student portal, it shows an error every time.")
    assert result["predicted_category"] == "technical_support"
    assert result["manual_review_required"] is False


def test_empty_input_routes_to_manual_review(router):
    result = router.predict("")
    assert result["manual_review_required"] is True
    assert result["predicted_category"] is None


def test_gibberish_input_routes_to_manual_review(router):
    result = router.predict("asdasdasd qweqwe zzz")
    assert result["manual_review_required"] is True


def test_probabilities_sum_to_one(router):
    result = router.predict("My mess food quality has been really bad this week.")
    total = sum(result["all_scores"].values())
    # all_scores values are rounded to 3 decimals for display, so allow for
    # the resulting rounding error instead of requiring exact equality.
    assert abs(total - 1.0) < 5e-3


def test_alternate_model_can_be_loaded():
    alt_router = SupportRouter(model_name="logistic_regression")
    result = alt_router.predict("My hostel room fan is broken, please fix it.")
    assert result["model_used"] == "logistic_regression"
