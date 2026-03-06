/**
 * Word2Vec Client for Spyral Notebooks
 * ======================================
 * A simple interface to the Word2Vec server running at localhost:5000.
 *
 * SETUP (paste this into your first Spyral cell and run it):
 *
 *   await Word2Vec.train("plato_republic.txt");  // train on a text file
 *   // -- or --
 *   await Word2Vec.load("plato_republic_word2vec.model"); // load saved model
 *
 * USAGE:
 *   Word2Vec.help()                          list all functions
 *   await Word2Vec.files()                   list available text files
 *   await Word2Vec.similar("justice")        words similar to "justice"
 *   await Word2Vec.analogy("man","king","woman")  word analogy
 *   await Word2Vec.concordance("justice")    keyword-in-context lines
 *   await Word2Vec.themes(8)                 discover 8 themes
 *   await Word2Vec.top(20)                   top 20 content words
 *   await Word2Vec.vector("justice")         raw word vector
 *   await Word2Vec.network()                 full network data
 */

const Word2Vec = (() => {

    const BASE = "http://localhost:5000";

    // ------------------------------------------------------------------ //
    // Internal helpers
    // ------------------------------------------------------------------ //

    async function _get(path, params = {}) {
        const url = new URL(BASE + path);
        Object.entries(params).forEach(([k, v]) => url.searchParams.set(k, v));
        const res = await fetch(url.toString());
        const json = await res.json();
        if (!json.ok) throw new Error(json.error);
        return json.data;
    }

    async function _post(path, body = {}) {
        const res = await fetch(BASE + path, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body)
        });
        const json = await res.json();
        if (!json.ok) throw new Error(json.error);
        return json.data;
    }

    function _log(msg) {
        console.log("[Word2Vec] " + msg);
    }

    // ------------------------------------------------------------------ //
    // Public API
    // ------------------------------------------------------------------ //

    return {

        /**
         * List available text files on the server.
         * @returns {string[]} array of filenames
         *
         * Example:
         *   let files = await Word2Vec.files();
         *   console.log(files);  // ["plato_republic.txt", ...]
         */
        files: async function () {
            return await _get("/api/files");
        },

        /**
         * List saved Word2Vec models on the server.
         * @returns {string[]} array of model filenames
         */
        models: async function () {
            return await _get("/api/models");
        },

        /**
         * Get the current model status.
         * @returns {object} { model, vocab_size, vector_size, text_file }
         */
        status: async function () {
            const s = await _get("/api/status");
            if (!s.model) {
                _log("No model loaded. Use Word2Vec.train() or Word2Vec.load().");
            } else {
                _log(`Model: ${s.text_file} | Vocab: ${s.vocab_size} words | Dims: ${s.vector_size}`);
            }
            return s;
        },

        /**
         * Train a new Word2Vec model on a text file.
         * The file must be in the server's 'files/' directory.
         * @param {string} filename - e.g. "plato_republic.txt"
         * @returns {object} { model_file, vocab_size, vector_size, sentences }
         *
         * Example:
         *   await Word2Vec.train("plato_republic.txt");
         */
        train: async function (filename) {
            _log(`Training on "${filename}" — this may take a moment...`);
            const result = await _post("/api/train", { file: filename });
            _log(`Done. Vocab: ${result.vocab_size} words, ${result.sentences} sentences.`);
            return result;
        },

        /**
         * Load a previously saved Word2Vec model.
         * Note: concordance() is not available on loaded models.
         * @param {string} modelName - e.g. "plato_republic_word2vec.model"
         * @returns {object} { model_file, vocab_size, vector_size }
         *
         * Example:
         *   await Word2Vec.load("plato_republic_word2vec.model");
         */
        load: async function (modelName) {
            _log(`Loading model "${modelName}"...`);
            const result = await _post("/api/load", { model: modelName });
            _log(`Done. Vocab: ${result.vocab_size} words.`);
            return result;
        },

        /**
         * Find words most similar to a given word.
         * @param {string} word
         * @param {number} [n=10] - number of results
         * @returns {Array<{word: string, similarity: number}>}
         *
         * Example:
         *   let results = await Word2Vec.similar("justice");
         *   results.forEach(r => console.log(r.word, r.similarity));
         */
        similar: async function (word, n = 10) {
            return await _post("/api/similar", { word, n });
        },

        /**
         * Compute a word analogy: a is to b as c is to ?
         * @param {string} a
         * @param {string} b
         * @param {string} c
         * @param {number} [n=5] - number of results
         * @returns {object} { query: string, results: [{word, similarity}] }
         *
         * Example:
         *   let r = await Word2Vec.analogy("man", "king", "woman");
         *   console.log(r.query);    // "man : king :: woman : ?"
         *   console.log(r.results);
         */
        analogy: async function (a, b, c, n = 5) {
            return await _post("/api/analogy", { a, b, c, n });
        },

        /**
         * Show keyword-in-context (concordance) lines for a word.
         * Only available after Word2Vec.train() — not after load().
         * @param {string} word
         * @param {number} [contextSize=10] - words of context on each side
         * @returns {object} { word, count, lines: string[] }
         *
         * Example:
         *   let c = await Word2Vec.concordance("justice");
         *   console.log(`${c.count} occurrences`);
         *   c.lines.slice(0, 10).forEach(l => console.log(l));
         */
        concordance: async function (word, contextSize = 10) {
            return await _post("/api/concordance", { word, context_size: contextSize });
        },

        /**
         * Discover thematic clusters in the vocabulary using K-means.
         * @param {number} [nClusters=10] - number of themes to find
         * @returns {object} { "1": [words], "2": [words], ... }
         *
         * Example:
         *   let themes = await Word2Vec.themes(8);
         *   Object.entries(themes).forEach(([n, words]) =>
         *       console.log(`Theme ${n}: ${words.join(", ")}`));
         */
        themes: async function (nClusters = 10) {
            return await _post("/api/themes", { n_clusters: nClusters });
        },

        /**
         * Get the top n vocabulary words (includes stopwords, ordered by frequency).
         * @param {number} [n=50]
         * @returns {string[]}
         */
        vocab: async function (n = 50) {
            return await _get("/api/vocab", { n });
        },

        /**
         * Get the top n content words (stopwords removed).
         * @param {number} [n=20]
         * @returns {string[]}
         *
         * Example:
         *   let words = await Word2Vec.top(20);
         *   console.log(words.join(", "));
         */
        top: async function (n = 20) {
            return await _get("/api/top", { n });
        },

        /**
         * Get the raw vector for a word.
         * @param {string} word
         * @returns {object} { word, vector: number[] }
         *
         * Example:
         *   let v = await Word2Vec.vector("justice");
         *   console.log(v.vector.slice(0, 5));  // first 5 dimensions
         */
        vector: async function (word) {
            return await _get("/api/vector/" + encodeURIComponent(word));
        },

        /**
         * Export and retrieve the word similarity network.
         * @param {number} [nCenter=20] - number of hub words
         * @param {number} [nSimilar=10] - similar words per hub
         * @returns {object} { nodes, links, network: { nodes[], links[], ... } }
         *
         * Example:
         *   let net = await Word2Vec.network();
         *   console.log(`${net.nodes} nodes, ${net.links} links`);
         */
        network: async function (nCenter = 20, nSimilar = 10) {
            return await _get("/api/network", { n_center: nCenter, n_similar: nSimilar });
        },

        /**
         * Print a summary of all available functions.
         */
        help: function () {
            const lines = [
                "Word2Vec Client — available functions",
                "======================================",
                "",
                "SETUP",
                "  await Word2Vec.train('filename.txt')       Train on a text file",
                "  await Word2Vec.load('name.model')          Load a saved model",
                "  await Word2Vec.status()                    Show current model info",
                "  await Word2Vec.files()                     List available text files",
                "  await Word2Vec.models()                    List saved models",
                "",
                "ANALYSIS",
                "  await Word2Vec.similar('word', n=10)       Most similar words",
                "  await Word2Vec.analogy('a','b','c', n=5)   Word analogy (a:b :: c:?)",
                "  await Word2Vec.concordance('word', ctx=10) Keyword-in-context lines",
                "  await Word2Vec.themes(nClusters=10)        Thematic clusters",
                "  await Word2Vec.top(n=20)                   Top content words",
                "  await Word2Vec.vocab(n=50)                 Top vocabulary words",
                "  await Word2Vec.vector('word')              Raw word vector",
                "  await Word2Vec.network(nCenter=20, nSim=10) Word network data",
            ];
            console.log(lines.join("\n"));
        }

    };

})();

// Confirm the library is loaded
console.log("[Word2Vec] Client library loaded. Type Word2Vec.help() to see available functions.");
