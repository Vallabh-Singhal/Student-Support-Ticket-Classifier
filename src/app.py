"""
Flask API for the student support request router.

Run:
    python src/app.py
Then:
    curl -X POST http://localhost:5000/predict \
         -H "Content-Type: application/json" \
         -d '{"text": "My hostel room fan is broken, please fix it."}'

Endpoints
---------
GET  /health            -> {"status": "ok", "model_used": "..."}
POST /predict            body: {"text": "..."}  (optionally {"model": "naive_bayes_baseline"|"logistic_regression"})
GET  /categories        -> category descriptions
"""

import os
import sys

from flask import Flask, jsonify, request

sys.path.insert(0, os.path.dirname(__file__))
from router import SupportRouter, CATEGORY_DESCRIPTIONS  # noqa: E402

app = Flask(__name__)

# Load once at startup; both trained models are available, default = active_model.json
_default_router = SupportRouter()
_routers_cache = {_default_router.model_name: _default_router}


def get_router(model_name: str = None) -> SupportRouter:
    if model_name is None:
        return _default_router
    if model_name not in _routers_cache:
        _routers_cache[model_name] = SupportRouter(model_name=model_name)
    return _routers_cache[model_name]


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_used": _default_router.model_name})


@app.route("/categories", methods=["GET"])
def categories():
    return jsonify(CATEGORY_DESCRIPTIONS)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "")
    model_name = data.get("model")  # optional override

    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "Field 'text' (non-empty string) is required."}), 400

    try:
        router = get_router(model_name)
    except FileNotFoundError:
        return jsonify({"error": f"Unknown model '{model_name}'."}), 400

    result = router.predict(text)
    return jsonify(result)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
