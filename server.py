"""
Flask REST API for Word2Vec Analyzer.
Wraps texts_word2vec.py functions as JSON endpoints.

Usage:
    python server.py
    python server.py --port 8080
"""

import argparse
import glob
import os

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from texts_word2vec import (
    STOPWORDS,
    cluster_themes,
    concordance,
    export_network,
    list_text_files,
    load_text,
    preprocess_for_training,
    train_word2vec,
)
from gensim.models import Word2Vec

app = Flask(__name__)
CORS(app)

# --------------------------------------------------------------------------- #
# Module-level state
# --------------------------------------------------------------------------- #
current_model = None       # gensim Word2Vec model
current_text = None        # raw text string (for concordance)
current_text_file = None   # file path that was trained on


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def ok(data):
    return jsonify({"ok": True, "data": data}), 200


def err(message, status=400):
    return jsonify({"ok": False, "error": message}), status


def require_model():
    if current_model is None:
        return err("No model loaded. Train or load a model first.", 409)
    return None


# --------------------------------------------------------------------------- #
# Static file serving
# --------------------------------------------------------------------------- #
@app.route("/")
def index():
    return send_from_directory(".", "network.html")


@app.route("/network_data.json")
def network_data():
    if not os.path.exists("network_data.json"):
        return err("network_data.json not found. Run /api/network first.", 404)
    return send_from_directory(".", "network_data.json")


@app.route("/word2vec_client.js")
def client_js():
    return send_from_directory(".", "word2vec_client.js")


# --------------------------------------------------------------------------- #
# API endpoints
# --------------------------------------------------------------------------- #

@app.get("/api/files")
def api_files():
    files = [os.path.basename(f) for f in list_text_files()]
    return ok(files)


@app.get("/api/models")
def api_models():
    models = [os.path.basename(p) for p in glob.glob("*_word2vec.model")]
    return ok(sorted(models))


@app.get("/api/status")
def api_status():
    if current_model is None:
        return ok({"model": None, "vocab_size": 0, "vector_size": 0, "text_file": None})
    return ok({
        "model": current_text_file,
        "vocab_size": len(current_model.wv),
        "vector_size": current_model.wv.vector_size,
        "text_file": current_text_file,
    })


@app.post("/api/train")
def api_train():
    global current_model, current_text, current_text_file

    body = request.get_json(silent=True) or {}
    filename = body.get("file")
    if not filename:
        return err("'file' field is required.")

    filepath = os.path.join("files", filename)
    if not os.path.exists(filepath):
        return err(f"File not found: {filepath}")

    try:
        text = load_text(filepath)
        sentences = preprocess_for_training(text)
        model = train_word2vec(sentences)

        base = os.path.splitext(filename)[0]
        model_path = f"{base}_word2vec.model"
        model.save(model_path)

        current_model = model
        current_text = text
        current_text_file = filepath

        return ok({
            "model_file": model_path,
            "vocab_size": len(model.wv),
            "vector_size": model.wv.vector_size,
            "sentences": len(sentences),
        })
    except Exception as exc:
        return err(str(exc), 500)


@app.post("/api/load")
def api_load():
    global current_model, current_text, current_text_file

    body = request.get_json(silent=True) or {}
    model_name = body.get("model")
    if not model_name:
        return err("'model' field is required.")

    if not os.path.exists(model_name):
        return err(f"Model file not found: {model_name}")

    try:
        model = Word2Vec.load(model_name)
        current_model = model
        current_text = None        # no text available when loading pre-trained
        current_text_file = model_name

        return ok({
            "model_file": model_name,
            "vocab_size": len(model.wv),
            "vector_size": model.wv.vector_size,
            "concordance_available": False,
        })
    except Exception as exc:
        return err(str(exc), 500)


@app.post("/api/similar")
def api_similar():
    guard = require_model()
    if guard:
        return guard

    body = request.get_json(silent=True) or {}
    word = (body.get("word") or "").lower()
    n = int(body.get("n", 10))

    if not word:
        return err("'word' field is required.")
    if word not in current_model.wv:
        return err(f"'{word}' not in vocabulary.")

    similar = current_model.wv.most_similar(word, topn=n)
    return ok([{"word": w, "similarity": round(s, 4)} for w, s in similar])


@app.post("/api/analogy")
def api_analogy():
    guard = require_model()
    if guard:
        return guard

    body = request.get_json(silent=True) or {}
    a = (body.get("a") or "").lower()
    b = (body.get("b") or "").lower()
    c = (body.get("c") or "").lower()
    n = int(body.get("n", 5))

    if not all([a, b, c]):
        return err("Fields 'a', 'b', and 'c' are required.")

    missing = [w for w in [a, b, c] if w not in current_model.wv]
    if missing:
        return err(f"Words not in vocabulary: {missing}")

    results = current_model.wv.most_similar(positive=[b, c], negative=[a], topn=n)
    return ok({
        "query": f"{a} : {b} :: {c} : ?",
        "results": [{"word": w, "similarity": round(s, 4)} for w, s in results],
    })


@app.get("/api/vector/<word>")
def api_vector(word):
    guard = require_model()
    if guard:
        return guard

    word = word.lower()
    if word not in current_model.wv:
        return err(f"'{word}' not in vocabulary.")

    vector = current_model.wv[word].tolist()
    return ok({"word": word, "vector": vector})


@app.post("/api/concordance")
def api_concordance():
    guard = require_model()
    if guard:
        return guard

    if current_text is None:
        return err("Concordance requires a trained model (no text available for loaded models).", 409)

    body = request.get_json(silent=True) or {}
    word = body.get("word")
    context_size = int(body.get("context_size", 10))

    if not word:
        return err("'word' field is required.")

    lines = concordance(current_text, word, context_size=context_size)
    return ok({"word": word, "count": len(lines), "lines": lines})


@app.post("/api/themes")
def api_themes():
    guard = require_model()
    if guard:
        return guard

    body = request.get_json(silent=True) or {}
    n_clusters = int(body.get("n_clusters", 10))

    try:
        clusters = cluster_themes(current_model, n_clusters=n_clusters)
        # Convert int keys to strings for JSON serialisation
        return ok({str(k + 1): v for k, v in clusters.items()})
    except Exception as exc:
        return err(str(exc), 500)


@app.get("/api/vocab")
def api_vocab():
    guard = require_model()
    if guard:
        return guard

    n = int(request.args.get("n", 50))
    words = current_model.wv.index_to_key[:n]
    return ok(list(words))


@app.get("/api/top")
def api_top():
    guard = require_model()
    if guard:
        return guard

    n = int(request.args.get("n", 20))
    content_words = []
    for word in current_model.wv.index_to_key:
        if word.lower() not in STOPWORDS and len(word) > 2:
            content_words.append(word)
        if len(content_words) >= n:
            break
    return ok(content_words)


@app.get("/api/network")
def api_network():
    guard = require_model()
    if guard:
        return guard

    n_center = int(request.args.get("n_center", 20))
    n_similar = int(request.args.get("n_similar", 10))

    try:
        output_file, n_nodes, n_links = export_network(
            current_model, n_center=n_center, n_similar=n_similar
        )
        with open(output_file) as f:
            import json
            data = json.load(f)
        return ok({"nodes": n_nodes, "links": n_links, "network": data})
    except Exception as exc:
        return err(str(exc), 500)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Word2Vec Flask API")
    parser.add_argument("--port", type=int, default=5000, help="Port to listen on")
    args = parser.parse_args()

    print(f"Starting Word2Vec API server on http://localhost:{args.port}")
    print("Press Ctrl+C to stop.")
    app.run(host="localhost", port=args.port, debug=False)
