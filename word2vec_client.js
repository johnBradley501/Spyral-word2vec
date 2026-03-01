/**
 * Word2Vec Client for Spyral Notebooks
 * ======================================
 * Standalone functions for querying the Word2Vec server at localhost:5000.
 * Results are displayed via Spyral's show() and also returned for further use.
 *
 * SETUP — paste this cell and run it first:
 *   await $.getScript("http://localhost:5000/word2vec_client.js");
 *
 * THEN TRAIN OR LOAD:
 *   await train("plato_republic.txt");
 *   await load("plato_republic_word2vec.model");
 *
 * FUNCTIONS:
 *   files()                         list available text files
 *   models()                        list saved models
 *   modelStatus()                   show current model info
 *   train(filename)                 train on a text file
 *   load(modelName)                 load a saved model
 *   similar(word, n=10)             most similar words
 *   analogy(a, b, c, n=5)          word analogy: a:b :: c:?
 *   concordance(word, context=10)   keyword-in-context lines
 *   themes(nClusters=10)            thematic clusters
 *   topWords(n=20)                  top content words
 *   vocab(n=50)                     top vocabulary words
 *   vector(word)                    raw word vector
 *   network(nCenter=20, nSim=10)    word network data
 */

var _W2V_BASE = "http://localhost:5000";

// ------------------------------------------------------------------ //
// Internal: fetch helpers
// ------------------------------------------------------------------ //

async function _w2v_get(path, params) {
    var url = new URL(_W2V_BASE + path);
    if (params) {
        Object.keys(params).forEach(function(k) {
            url.searchParams.set(k, params[k]);
        });
    }
    var res = await fetch(url.toString());
    var json = await res.json();
    if (!json.ok) { show("<p style='color:red'>[Word2Vec] " + json.error + "</p>"); return null; }
    return json.data;
}

async function _w2v_post(path, body) {
    var res = await fetch(_W2V_BASE + path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body || {})
    });
    var json = await res.json();
    if (!json.ok) { show("<p style='color:red'>[Word2Vec] " + json.error + "</p>"); return null; }
    return json.data;
}

// ------------------------------------------------------------------ //
// Internal: HTML formatters
// ------------------------------------------------------------------ //

function _w2v_h(tag, content, attrs) {
    var a = attrs ? " " + attrs : "";
    return "<" + tag + a + ">" + content + "</" + tag + ">";
}

function _w2v_heading(text) {
    return _w2v_h("p", _w2v_h("strong", text));
}

function _w2v_wordList(words) {
    return _w2v_h("p", words.join(" &nbsp;·&nbsp; "));
}

function _w2v_similarTable(rows) {
    var header = _w2v_h("tr",
        _w2v_h("th", "Word", "style='text-align:left;padding-right:2em'") +
        _w2v_h("th", "Similarity", "style='text-align:right'"));
    var body = rows.map(function(r) {
        var bar = Math.round(r.similarity * 100);
        return _w2v_h("tr",
            _w2v_h("td", r.word, "style='padding-right:2em'") +
            _w2v_h("td", r.similarity.toFixed(4), "style='text-align:right;font-family:monospace'") +
            _w2v_h("td",
                _w2v_h("div", "", "style='width:" + bar + "px;height:8px;background:#4a90d9;margin-left:1em'"),
                "style='width:110px'")
        );
    }).join("");
    return _w2v_h("table", header + body, "style='border-collapse:collapse'");
}

function _w2v_kwicLines(lines) {
    var rows = lines.map(function(line) {
        // Bold the keyword (it is wrapped in [...] in the raw line)
        var html = line.replace(/\[([A-Z]+)\]/, _w2v_h("strong", "$1"));
        return _w2v_h("div", html, "style='font-family:monospace;white-space:pre;margin:2px 0'");
    }).join("");
    return _w2v_h("div", rows, "style='overflow-x:auto'");
}

function _w2v_themes(clusters) {
    return Object.keys(clusters).map(function(k) {
        return _w2v_h("p",
            _w2v_h("strong", "Theme " + k + ": ") +
            clusters[k].join(", "));
    }).join("");
}

// ------------------------------------------------------------------ //
// Public functions
// ------------------------------------------------------------------ //

/** List available text files in the server's files/ directory. */
async function files() {
    var data = await _w2v_get("/api/files");
    if (!data) return null;
    show(_w2v_heading("Available text files") + _w2v_wordList(data));
    return data;
}

/** List saved Word2Vec model files. */
async function models() {
    var data = await _w2v_get("/api/models");
    if (!data) return null;
    show(_w2v_heading("Saved models") + _w2v_wordList(data));
    return data;
}

/** Show current model status (vocab size, dimensions, source file). */
async function modelStatus() {
    var s = await _w2v_get("/api/status");
    if (!s) return null;
    var html;
    if (!s.model) {
        html = _w2v_h("p", "<em>No model loaded. Use train() or load().</em>");
    } else {
        html = _w2v_heading("Model status") +
            _w2v_h("p",
                "File: " + _w2v_h("strong", s.text_file) + _w2v_h("br", "") +
                "Vocabulary: " + _w2v_h("strong", s.vocab_size + " words") + _w2v_h("br", "") +
                "Dimensions: " + _w2v_h("strong", s.vector_size));
    }
    show(html);
    return s;
}

/** Train a Word2Vec model on a text file in the server's files/ directory. */
async function train(filename) {
    show(_w2v_h("p", "<em>Training on '" + filename + "' — please wait...</em>"));
    var result = await _w2v_post("/api/train", { file: filename });
    if (!result) return null;
    show(_w2v_heading("Training complete: " + filename) +
        _w2v_h("p",
            "Model saved as: " + _w2v_h("strong", result.model_file) + _w2v_h("br", "") +
            "Vocabulary: " + _w2v_h("strong", result.vocab_size + " words") + _w2v_h("br", "") +
            "Sentences: " + _w2v_h("strong", result.sentences)));
    return result;
}

/** Load a previously saved Word2Vec model. */
async function load(modelName) {
    show(_w2v_h("p", "<em>Loading '" + modelName + "'...</em>"));
    var result = await _w2v_post("/api/load", { model: modelName });
    if (!result) return null;
    show(_w2v_heading("Model loaded: " + modelName) +
        _w2v_h("p", "Vocabulary: " + _w2v_h("strong", result.vocab_size + " words")));
    return result;
}

/** Find words most similar to the given word. */
async function similar(word, n) {
    var data = await _w2v_post("/api/similar", { word: word, n: n || 10 });
    if (!data) return null;
    show(_w2v_heading("Words similar to &ldquo;" + word + "&rdquo;") +
        _w2v_similarTable(data));
    return data;
}

/** Compute a word analogy: a is to b as c is to ? */
async function analogy(a, b, c, n) {
    var data = await _w2v_post("/api/analogy", { a: a, b: b, c: c, n: n || 5 });
    if (!data) return null;
    show(_w2v_heading("Analogy: " + data.query) +
        _w2v_similarTable(data.results));
    return data;
}

/** Show keyword-in-context lines for a word. Requires train(), not load(). */
async function concordance(word, contextSize) {
    var data = await _w2v_post("/api/concordance", { word: word, context_size: contextSize || 10 });
    if (!data) return null;
    show(_w2v_heading("Concordance for &ldquo;" + word + "&rdquo; (" + data.count + " occurrences)") +
        _w2v_kwicLines(data.lines));
    return data;
}

/** Discover thematic clusters in the vocabulary using K-means. */
async function themes(nClusters) {
    var data = await _w2v_post("/api/themes", { n_clusters: nClusters || 10 });
    if (!data) return null;
    show(_w2v_heading("Thematic clusters") + _w2v_themes(data));
    return data;
}

/** Get the top n content words (stopwords removed). */
async function topWords(n) {
    var data = await _w2v_get("/api/top", { n: n || 20 });
    if (!data) return null;
    show(_w2v_heading("Top content words") + _w2v_wordList(data));
    return data;
}

/** Get the top n vocabulary words (includes all words, ordered by frequency). */
async function vocab(n) {
    var data = await _w2v_get("/api/vocab", { n: n || 50 });
    if (!data) return null;
    show(_w2v_heading("Top vocabulary words") + _w2v_wordList(data));
    return data;
}

/** Get the raw vector for a word as an array of numbers. */
async function vector(word) {
    var data = await _w2v_get("/api/vector/" + encodeURIComponent(word));
    if (!data) return null;
    var preview = data.vector.slice(0, 10).map(function(v) {
        return v.toFixed(4);
    }).join(", ");
    show(_w2v_heading("Vector for &ldquo;" + data.word + "&rdquo;") +
        _w2v_h("p", _w2v_h("code", "[" + preview + ", &hellip;]")) +
        _w2v_h("p", "(" + data.vector.length + " dimensions total)"));
    return data;
}

/** Export and retrieve the word similarity network. */
async function network(nCenter, nSimilar) {
    var data = await _w2v_get("/api/network", { n_center: nCenter || 20, n_similar: nSimilar || 10 });
    if (!data) return null;
    show(_w2v_heading("Network exported") +
        _w2v_h("p",
            "Nodes: " + _w2v_h("strong", data.nodes) + _w2v_h("br", "") +
            "Links: " + _w2v_h("strong", data.links)));
    return data;
}

show(_w2v_h("p", "<strong>Word2Vec client loaded.</strong> Functions available: " +
    "train, load, modelStatus, files, models, similar, analogy, concordance, themes, topWords, vocab, vector, network"));
