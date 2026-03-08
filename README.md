# Text Word2Vec Analyzer

A Python program that trains Word2Vec models on text files to explore semantic relationships between words.
* The software started life as an exploratory tool to provide a CLI interface to create and interact with Word2Vec.  It was created by Geoffrey Rockwell using 
Claude code.  The first part of this README page focuses on the use of this CLI interface.
* John Bradley then used Claude code to transform the CLI interface into a tool suitable for use with Spyral by expressing its actions through an http API. The second part of this README file (starting with section *Flask REST API Server* describes how it operates.

Claude Code created a JavaScript module to define functions for use in Spyral.  John Bradley has transferred this into a Spyral Notebook library file. URL pointers to it, and an example notebook
that makes use of this Word2Vec server can be found in section *Spyral Notebook Integration* below.

## Requirements

- Python 3.8+
- gensim
- scikit-learn
- numpy
- flask
- flask-cors

Install dependencies:

```bash
pip install gensim scikit-learn numpy flask flask-cors
```

## Files

- `texts_word2vec.py` - CLI program (interactive terminal mode)
- `server.py` - Flask REST API server
- `word2vec_client.js` - JavaScript client library for Spyral Notebooks
- `network.html` - Interactive D3.js network visualization
- `files/` - Directory containing text files to analyze
- `*_word2vec.model` - Trained models (generated after running)

## Usage

1. Place text files (`.txt`) in the `files/` directory
2. Run the program:

```bash
python3 texts_word2vec.py
```

3. Select a text file from the list:

```
============================================================
Available Text Files
============================================================
  1. plato_republic.txt (1.2 MB)
  2. moby_dick.txt (1.3 MB)
  3. war_and_peace.txt (3.2 MB)
------------------------------------------------------------
Select a file (1-3): 1
```

The program will:
1. Load and preprocess the selected text
2. Train a Word2Vec model
3. Save the model as `<filename>_word2vec.model`
4. Enter interactive mode for exploration

## Interactive Commands

| Command | Description | Example |
|---------|-------------|---------|
| `similar <word>` | Find words with similar meanings | `similar justice` |
| `analogy <a> <b> <c>` | Compute word analogies (a:b :: c:?) | `analogy man king woman` |
| `vector <word>` | Display word vector (first 10 dimensions) | `vector soul` |
| `conc <word>` | Show concordance (keyword in context) | `conc justice` |
| `themes [n]` | Discover n themes via clustering (default 10) | `themes 15` |
| `voyant` | Open text in Voyant Tools for visualization | `voyant` |
| `vocab [n]` | Show top n vocabulary words (default 50) | `vocab 100` |
| `quit` | Exit the program | `quit` |

## Concordance

The `conc` command displays a keyword-in-context (KWIC) concordance, showing each occurrence of a word with 10 words on either side:

```
> conc justice

Concordance for 'justice' (363 occurrences):
--------------------------------------------------------------------------------
         the search after [JUSTICE] the nature of which is first
    sophistical notions of [JUSTICE] and concluding like some of the
```

This helps you see how a word is used in different contexts throughout the text.

## Theme Discovery

The `themes` command uses K-means clustering on word vectors to discover semantic themes:

```
> themes 10

Discovered Themes (10 clusters)
============================================================

Theme 1:
  justice, injustice, good, evil, just, unjust, man, better

Theme 2:
  thrasymachus, socrates, adeimantus, answer, agree, suppose
...
```

Words that appear in similar contexts cluster together, revealing the text's major concerns.

Adjust the number of clusters with `themes 15` or `themes 5` to see different granularities.

## Voyant Tools Integration

The `voyant` command opens [Voyant Tools](https://voyant-tools.org/) for additional text analysis and visualization:

```
> voyant

Voyant Tools opened in browser.
File path copied to clipboard: /path/to/files/plato_republic.txt

To upload the text:
  1. Click 'Upload' in Voyant
  2. Drag 'plato_republic.txt' from the Finder window to Voyant
     OR click 'Choose File' and paste the path (Cmd+Shift+G, then Cmd+V)
```

The command:
- Opens Voyant Tools in your browser
- Copies the full file path to your clipboard
- Opens Finder with the text file selected for easy drag-and-drop

Voyant provides word clouds, frequency trends, corpus readers, and other visualizations that complement the Word2Vec analysis.

## Model Parameters

- **Vector size**: 100 dimensions
- **Window size**: 5 words
- **Minimum word count**: 5 occurrences
- **Training epochs**: 10

## Adding New Texts

1. Download or create a `.txt` file
2. Place it in the `files/` directory
3. Run `python3 texts_word2vec.py`
4. Select your new file from the list

The program automatically strips Project Gutenberg headers/footers if present.

## Customization

Modify parameters in the `train_word2vec()` function:

```python
model = train_word2vec(
    sentences,
    vector_size=100,  # Embedding dimensions
    window=5,         # Context window size
    min_count=5       # Minimum word frequency
)
```

## Loading a Saved Model

```python
from gensim.models import Word2Vec

model = Word2Vec.load('plato_republic_word2vec.model')
similar = model.wv.most_similar('justice', topn=10)
```

## Example Texts

You can download texts from [Project Gutenberg](https://www.gutenberg.org/):

- Philosophy: Plato's Republic, Aristotle's Ethics, Kant's Critique
- Literature: Shakespeare, Jane Austen, Charles Dickens
- Science: Darwin's Origin of Species, Newton's Principia

---

## Flask REST API Server

`server.py` exposes all Word2Vec functionality as a local JSON API, allowing browser-based tools to query the model without using the terminal.

### Starting the server

```bash
python server.py             # runs on http://localhost:5000
python server.py --port 8080
```

The server also serves `network.html` at `/` and the Spyral client library at `/word2vec_client.js`.

### API Endpoints

| Method | Path | Body / Params | Description |
|--------|------|---------------|-------------|
| GET | `/api/files` | — | List `.txt` files in `files/` |
| GET | `/api/models` | — | List saved `*_word2vec.model` files |
| GET | `/api/status` | — | Current model name, vocab size, vector dims |
| POST | `/api/train` | `{"file":"plato_republic.txt"}` | Load text, train model, save to disk |
| POST | `/api/load` | `{"model":"plato_republic_word2vec.model"}` | Load a pre-trained model |
| POST | `/api/similar` | `{"word":"justice","n":10}` | Most similar words |
| POST | `/api/analogy` | `{"a":"man","b":"king","c":"woman","n":5}` | Word analogy |
| GET | `/api/vector/<word>` | — | Full word vector as array |
| POST | `/api/concordance` | `{"word":"justice","context_size":10}` | KWIC concordance lines |
| POST | `/api/themes` | `{"n_clusters":10}` | K-means theme clusters |
| GET | `/api/vocab` | `?n=50` | Top n vocabulary words |
| GET | `/api/top` | `?n=20` | Top n content words (stopwords removed) |
| GET | `/api/network` | `?n_center=20&n_similar=10` | Export network data and return JSON |

All responses use the envelope `{"ok": true, "data": ...}` or `{"ok": false, "error": "..."}`.

### Quick test with curl

```bash
# List available text files
curl http://localhost:5000/api/files

# Train a model
curl -X POST http://localhost:5000/api/train \
     -H "Content-Type: application/json" \
     -d '{"file":"plato_republic.txt"}'

# Find similar words
curl -X POST http://localhost:5000/api/similar \
     -H "Content-Type: application/json" \
     -d '{"word":"justice","n":10}'
```

---

## Spyral Notebook Integration

`word2vec_client.js` is a JavaScript client library for use in [Voyant Tools Spyral Notebooks](https://voyant-tools.org/spyral/). It wraps the REST API in simple standalone functions that display formatted results using Spyral's `show()`.

### Setup (paste into your first Spyral cell)

```javascript
await $.getScript("http://localhost:5000/word2vec_client.js");
```

### A Word2Vec Spyral Library

A Word2Vec client library has been created that incorporates most of the functions and processes presented in `word2vec_client.js`. You can find it at [https://voyant-tools.org/spyral/johnBradley501@gh/Word2Vec/](https://voyant-tools.org/spyral/johnBradley501@gh/Word2Vec/). Import this to make use of the JavaScript client library.

You can see an example of its use [here](https://voyant-tools.org/spyral/johnBradley501@gh/RepublicWord2Vec/)

### Train or load a model

```javascript
await train("plato_republic.txt");
// -- or --
await load("plato_republic_word2vec.model");
```

### Available functions

| Function | Description |
|----------|-------------|
| `train(filename)` | Train on a text file |
| `load(modelName)` | Load a saved model |
| `modelStatus()` | Show current model info |
| `files()` | List available text files |
| `models()` | List saved models |
| `similar(word, n=10)` | Most similar words |
| `analogy(a, b, c, n=5)` | Word analogy (a:b :: c:?) |
| `concordance(word, context=10)` | Keyword-in-context lines |
| `themes(nClusters=10)` | Thematic clusters |
| `topWords(n=20)` | Top content words |
| `vocab(n=50)` | Top vocabulary words |
| `vector(word)` | Raw word vector |
| `network(nCenter=20, nSimilar=10)` | Export network data |
| `drawNetwork(netData, w, h)` | Render interactive D3 graph in Spyral |

Each function displays its results as formatted HTML in the Spyral cell output area and also returns the raw data for further use.

### Network visualization in Spyral

```javascript
// Load D3 once per session
await $.getScript("https://d3js.org/d3.v7.min.js");

// Generate and draw the network
var net = await network();
await drawNetwork(net);
```

The graph supports zoom, pan, drag, hover tooltips, and toggling between PCA and force-directed layouts.
