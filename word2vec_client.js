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
 *   drawNetwork(netData, w, h)      render D3 graph in Spyral (requires D3)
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

/**
 * Render the word network as an interactive D3 force-directed graph inside Spyral.
 * D3 v7 must be loaded first:  await $.getScript("https://d3js.org/d3.v7.min.js");
 *
 * @param {object} netData  The return value of network(), or its .network property
 * @param {number} [w=820]  Width of the SVG in pixels
 * @param {number} [h=560]  Height of the SVG in pixels
 *
 * Example:
 *   await $.getScript("https://d3js.org/d3.v7.min.js");
 *   var net = await network();
 *   await drawNetwork(net);
 */
async function drawNetwork(netData, w, h) {
    var W = w || 820;
    var H = h || 560;

    // Accept either the full network() return value or just the inner network object
    var data = (netData && netData.network) ? netData.network : netData;
    if (!data || !data.nodes) {
        show(_w2v_h("p", "<span style='color:red'>drawNetwork: no network data. Run network() first.</span>"));
        return;
    }

    // Load D3 if not already present
    if (typeof d3 === 'undefined') {
        show(_w2v_h("p", "<em>Loading D3...</em>"));
        await $.getScript("https://d3js.org/d3.v7.min.js");
        await new Promise(function(r) { setTimeout(r, 100); });
    }

    var uid = "w2v_" + Date.now();

    // ---- Build HTML shell ----
    var btnStyle = "padding:4px 12px;margin-right:6px;cursor:pointer;border:1px solid #ccc;border-radius:3px;background:#fff;font-size:12px";
    var html =
        '<div id="' + uid + '" style="position:relative;font-family:sans-serif;user-select:none">' +
            '<div style="margin-bottom:6px">' +
                '<button id="' + uid + '_freeze" style="' + btnStyle + '">Freeze</button>' +
                '<button id="' + uid + '_layout" style="' + btnStyle + '">Switch to Force Layout</button>' +
                '<span id="' + uid + '_info" style="font-size:12px;color:#888"></span>' +
            '</div>' +
            '<svg id="' + uid + '_svg" width="' + W + '" height="' + H + '" ' +
                'style="border:1px solid #ddd;border-radius:4px;background:#fafafa;display:block"></svg>' +
            '<div id="' + uid + '_tip" style="position:absolute;background:rgba(0,0,0,0.78);' +
                'color:#fff;padding:5px 10px;border-radius:4px;font-size:12px;' +
                'pointer-events:none;display:none;z-index:10"></div>' +
        '</div>';

    show(html);

    // Wait for the DOM to settle
    await new Promise(function(r) { setTimeout(r, 150); });

    // ---- State ----
    var frozen = false;
    var usePCA = true;
    var simulation;

    var nodes = data.nodes.map(function(n) { return Object.assign({}, n); });
    var links = data.links.map(function(l) { return Object.assign({}, l); });

    var svgEl  = document.getElementById(uid + '_svg');
    var tipEl  = document.getElementById(uid + '_tip');
    var infoEl = document.getElementById(uid + '_info');
    var container = document.getElementById(uid);

    infoEl.textContent = nodes.length + ' nodes · ' + links.length + ' links';

    var svg = d3.select(svgEl);
    var g = svg.append('g');

    // Zoom
    svg.call(d3.zoom()
        .scaleExtent([0.1, 4])
        .on('zoom', function(event) { g.attr('transform', event.transform); })
    );

    // ---- Render function ----
    function render() {
        g.selectAll('*').remove();

        if (usePCA) {
            nodes.forEach(function(n) {
                if (n.px !== undefined) { n.x = n.px; n.y = n.py; n.fx = n.px; n.fy = n.py; }
            });
        } else {
            nodes.forEach(function(n) { n.fx = null; n.fy = null; });
        }

        simulation = d3.forceSimulation(nodes)
            .force('link', d3.forceLink(links).id(function(d) { return d.id; }).distance(60))
            .force('charge', d3.forceManyBody().strength(usePCA ? -30 : -150))
            .force('collision', d3.forceCollide().radius(20));

        if (!usePCA) {
            simulation
                .force('center', d3.forceCenter(W / 2, H / 2))
                .force('radial', d3.forceRadial(Math.min(W, H) / 3, W / 2, H / 2).strength(0.1));
        }

        var link = g.append('g').selectAll('line')
            .data(links).join('line')
            .attr('stroke', '#ccc')
            .attr('stroke-opacity', 0.6)
            .attr('stroke-width', function(d) { return Math.max(1, d.similarity * 3); });

        var node = g.append('g').selectAll('g')
            .data(nodes).join('g')
            .style('cursor', 'pointer')
            .call(d3.drag()
                .on('start', function(event) {
                    if (!event.active && !frozen) simulation.alphaTarget(0.3).restart();
                    event.subject.fx = event.subject.x;
                    event.subject.fy = event.subject.y;
                })
                .on('drag', function(event) {
                    event.subject.fx = event.x;
                    event.subject.fy = event.y;
                })
                .on('end', function(event) {
                    if (!event.active && !frozen) simulation.alphaTarget(0);
                    if (!frozen) { event.subject.fx = null; event.subject.fy = null; }
                })
            );

        node.append('circle')
            .attr('r', function(d) { return d.type === 'center' ? 10 : 7; })
            .attr('fill', function(d) { return d.type === 'center' ? '#e67e22' : '#3498db'; })
            .attr('stroke', '#fff')
            .attr('stroke-width', 1.5);

        node.append('text')
            .text(function(d) { return d.id; })
            .attr('dy', function(d) { return d.type === 'center' ? 20 : 17; })
            .attr('text-anchor', 'middle')
            .attr('font-size', '10px')
            .attr('fill', '#333')
            .style('pointer-events', 'none');

        node.on('mouseover', function(event, d) {
            var rect = container.getBoundingClientRect();
            tipEl.style.left = (event.clientX - rect.left + 12) + 'px';
            tipEl.style.top  = (event.clientY - rect.top  - 10) + 'px';
            tipEl.innerHTML = '<strong>' + d.id + '</strong> &mdash; ' +
                (d.type === 'center' ? 'hub word' : 'similar word');
            tipEl.style.display = 'block';
            link.attr('stroke', function(l) {
                return (l.source.id === d.id || l.target.id === d.id) ? '#e67e22' : '#ccc';
            }).attr('stroke-opacity', function(l) {
                return (l.source.id === d.id || l.target.id === d.id) ? 1 : 0.15;
            });
        }).on('mousemove', function(event) {
            var rect = container.getBoundingClientRect();
            tipEl.style.left = (event.clientX - rect.left + 12) + 'px';
            tipEl.style.top  = (event.clientY - rect.top  - 10) + 'px';
        }).on('mouseout', function() {
            tipEl.style.display = 'none';
            link.attr('stroke', '#ccc').attr('stroke-opacity', 0.6);
        });

        simulation.on('tick', function() {
            link
                .attr('x1', function(d) { return d.source.x; })
                .attr('y1', function(d) { return d.source.y; })
                .attr('x2', function(d) { return d.target.x; })
                .attr('y2', function(d) { return d.target.y; });
            node.attr('transform', function(d) {
                return 'translate(' + d.x + ',' + d.y + ')';
            });
        });

        if (frozen) simulation.stop();
    }

    // ---- Button handlers ----
    document.getElementById(uid + '_freeze').addEventListener('click', function() {
        frozen = !frozen;
        this.textContent = frozen ? 'Unfreeze' : 'Freeze';
        if (simulation) {
            if (frozen) simulation.stop();
            else simulation.alpha(0.3).restart();
        }
    });

    document.getElementById(uid + '_layout').addEventListener('click', function() {
        usePCA = !usePCA;
        this.textContent = usePCA ? 'Switch to Force Layout' : 'Switch to PCA Layout';
        render();
    });

    render();
}

show(_w2v_h("p", "<strong>Word2Vec client loaded.</strong> Functions available: " +
    "train, load, modelStatus, files, models, similar, analogy, concordance, themes, topWords, vocab, vector, network, drawNetwork"));
