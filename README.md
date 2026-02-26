# Text Word2Vec Analyzer

A Python program that trains Word2Vec models on text files to explore semantic relationships between words.

## Requirements

- Python 3.8+
- gensim
- scikit-learn
- numpy

Install dependencies:

```bash
pip install gensim scikit-learn numpy
```

## Files

- `texts_word2vec.py` - Main program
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
