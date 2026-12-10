"""
Simple interactive command-line demo — no server required.

Run:
    python src/cli.py
Then type a support request and press Enter. Type 'quit' to exit.

Non-interactive single-shot mode:
    python src/cli.py "My hostel wifi is not working"
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from router import SupportRouter  # noqa: E402


def print_result(result: dict):
    print("-" * 60)
    print(f"Input          : {result['input_text']}")
    print(f"Predicted      : {result['predicted_category']}")
    print(f"Confidence     : {result['confidence']}")
    print(f"Margin         : {result['margin']}")
    print(f"Manual review? : {result['manual_review_required']}", end="")
    if result["review_reason"]:
        print(f"  ({result['review_reason']})")
    else:
        print()
    print(f"All scores     : {json.dumps(result['all_scores'])}")
    print("-" * 60)


def main():
    router = SupportRouter()
    print(f"Student Support Router — serving model: {router.model_name}")

    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        print_result(router.predict(text))
        return

    print("Type a support request (or 'quit' to exit):")
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"quit", "exit"}:
            break
        if not text:
            continue
        print_result(router.predict(text))


if __name__ == "__main__":
    main()
