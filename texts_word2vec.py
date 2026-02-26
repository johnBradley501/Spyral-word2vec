"""
Word2Vec analysis for text files
Place text files in the 'files' directory to analyze them.
"""

import re
import os
import glob
import json
import subprocess
import time
import webbrowser
import numpy as np
from gensim.models import Word2Vec
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from collections import Counter

FILES_DIR = 'files'

# Common stopwords to filter out when finding content words
STOPWORDS = {
    'the', 'and', 'that', 'which', 'this', 'with', 'from', 'your', 'have',
    'has', 'had', 'was', 'were', 'are', 'been', 'being', 'will', 'would',
    'could', 'should', 'may', 'might', 'must', 'shall', 'can', 'need',
    'not', 'but', 'for', 'you', 'all', 'any', 'her', 'his', 'its', 'our',
    'their', 'them', 'they', 'she', 'him', 'who', 'whom', 'what', 'when',
    'where', 'why', 'how', 'each', 'few', 'more', 'most', 'other', 'some',
    'such', 'than', 'too', 'very', 'just', 'also', 'now', 'only', 'then',
    'there', 'here', 'into', 'over', 'after', 'before', 'between', 'under',
    'again', 'further', 'once', 'does', 'did', 'doing', 'done', 'said',
    'say', 'says', 'saying', 'get', 'got', 'getting', 'make', 'made',
    'making', 'take', 'took', 'taking', 'come', 'came', 'coming', 'give',
    'gave', 'giving', 'see', 'saw', 'seeing', 'know', 'knew', 'knowing',
    'think', 'thought', 'thinking', 'well', 'back', 'even', 'still', 'way',
    'about', 'through', 'during', 'while', 'because', 'against', 'without',
    'within', 'along', 'following', 'across', 'behind', 'beyond', 'plus',
    'except', 'upon', 'toward', 'like', 'much', 'many', 'own', 'same',
    'both', 'another', 'every', 'those', 'these', 'itself', 'himself',
    'herself', 'themselves', 'myself', 'yourself', 'ourselves', 'one',
    'two', 'three', 'four', 'five', 'first', 'second', 'last', 'new',
    'old', 'great', 'good', 'long', 'little', 'own', 'always', 'never'
}


def list_text_files():
    """List all text files in the files directory."""
    if not os.path.exists(FILES_DIR):
        os.makedirs(FILES_DIR)
        return []

    patterns = ['*.txt', '*.text', '*.TXT']
    seen = set()
    files = []
    for pattern in patterns:
        for f in glob.glob(os.path.join(FILES_DIR, pattern)):
            key = os.path.normcase(os.path.abspath(f))
            if key not in seen:
                seen.add(key)
                files.append(f)

    return sorted(files)


def select_text_file():
    """Display available text files and let user select one or all."""
    files = list_text_files()

    if not files:
        print(f"\nNo text files found in '{FILES_DIR}/' directory.")
        print(f"Please add .txt files to the '{FILES_DIR}/' folder and run again.")
        return None

    print("\n" + "="*60)
    print("Available Text Files")
    print("="*60)

    for i, filepath in enumerate(files, 1):
        filename = os.path.basename(filepath)
        # Get file size
        size = os.path.getsize(filepath)
        if size > 1024*1024:
            size_str = f"{size/(1024*1024):.1f} MB"
        elif size > 1024:
            size_str = f"{size/1024:.1f} KB"
        else:
            size_str = f"{size} bytes"
        print(f"  {i}. {filename} ({size_str})")

    # Add option to combine all files
    if len(files) > 1:
        print(f"  {len(files) + 1}. ** ALL FILES COMBINED **")

    print("-"*60)

    max_choice = len(files) + 1 if len(files) > 1 else len(files)

    while True:
        try:
            choice = input(f"Select a file (1-{max_choice}): ").strip()
            idx = int(choice) - 1
            if 0 <= idx < len(files):
                return files[idx]
            elif len(files) > 1 and idx == len(files):
                # Return all files as a list
                return files
            else:
                print(f"Please enter a number between 1 and {max_choice}")
        except ValueError:
            print("Please enter a valid number")
        except EOFError:
            return None


def load_text(filepath):
    """Load text file and return cleaned text."""
    with open(filepath, 'r', encoding='utf-8') as f:
        text = f.read()

    # Remove Project Gutenberg header/footer if present
    start_marker = "*** START OF THE PROJECT GUTENBERG EBOOK"
    end_marker = "*** END OF THE PROJECT GUTENBERG EBOOK"

    if start_marker in text:
        text = text.split(start_marker)[1]
    if end_marker in text:
        text = text.split(end_marker)[0]

    return text


def preprocess_for_training(text):
    """Preprocess text into sentences of words for Word2Vec training."""
    # Split into sentences (simple approach using punctuation)
    sentences = re.split(r'[.!?]', text)

    # Tokenize and clean each sentence
    processed_sentences = []
    for sentence in sentences:
        # Lowercase and keep only alphabetic words
        words = re.findall(r'[a-zA-Z]+', sentence.lower())
        # Filter short words
        words = [w for w in words if len(w) > 2]
        if words:
            processed_sentences.append(words)

    return processed_sentences


def concordance(text, word, context_size=10):
    """
    Generate a concordance for a word showing context on either side.

    Args:
        text: The source text
        word: The word to search for
        context_size: Number of words to show on each side (default 10)

    Returns:
        List of concordance lines with the keyword centered
    """
    # Tokenize text while preserving word positions
    words = re.findall(r'[a-zA-Z]+', text)
    words_lower = [w.lower() for w in words]

    target = word.lower()
    results = []

    for i, w in enumerate(words_lower):
        if w == target:
            # Get context words
            start = max(0, i - context_size)
            end = min(len(words), i + context_size + 1)

            left_words = words[start:i]
            keyword = words[i]
            right_words = words[i+1:end]

            # Format: right-align left context, center keyword, left-align right
            left_context = ' '.join(left_words)
            right_context = ' '.join(right_words)

            # Create formatted line
            line = f"{left_context:>50} [{keyword.upper()}] {right_context}"
            results.append(line)

    return results


def train_word2vec(sentences, vector_size=100, window=5, min_count=5):
    """Train Word2Vec model on sentences."""
    model = Word2Vec(
        sentences=sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        workers=4,
        epochs=10
    )
    return model


def cluster_themes(model, n_clusters=10, top_words=15):
    """
    Cluster word vectors to discover themes.

    Args:
        model: Trained Word2Vec model
        n_clusters: Number of theme clusters to find
        top_words: Number of representative words per cluster

    Returns:
        Dictionary mapping cluster ID to list of words
    """
    # Get all words and their vectors
    words = list(model.wv.index_to_key)
    vectors = np.array([model.wv[word] for word in words])

    # Perform K-means clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(vectors)

    # Group words by cluster
    clusters = {}
    for word, label in zip(words, labels):
        if label not in clusters:
            clusters[label] = []
        clusters[label].append(word)

    # For each cluster, find words closest to centroid
    themed_clusters = {}
    for cluster_id in range(n_clusters):
        centroid = kmeans.cluster_centers_[cluster_id]
        cluster_words = clusters[cluster_id]

        # Calculate distance to centroid for each word in cluster
        distances = []
        for word in cluster_words:
            vec = model.wv[word]
            dist = np.linalg.norm(vec - centroid)
            distances.append((word, dist))

        # Sort by distance (closest first) and take top words
        distances.sort(key=lambda x: x[1])
        themed_clusters[cluster_id] = [w for w, d in distances[:top_words]]

    return themed_clusters


def display_themes(model, n_clusters=10):
    """Display discovered themes from word vector clustering."""
    print("\n" + "="*60)
    print(f"Discovered Themes ({n_clusters} clusters)")
    print("="*60)

    clusters = cluster_themes(model, n_clusters=n_clusters)

    for cluster_id in sorted(clusters.keys()):
        words = clusters[cluster_id]
        print(f"\nTheme {cluster_id + 1}:")
        print("  " + ", ".join(words))

    return clusters


def launch_voyant(text_file):
    """
    Launch Voyant Tools and prepare a local text file for upload.

    Opens Voyant Tools, copies the file path to clipboard, and opens
    the containing folder so the user can drag-and-drop the file.

    Args:
        text_file: Path to the text file to analyze
    """
    abs_path = os.path.abspath(text_file)
    filename = os.path.basename(abs_path)

    # Copy file path to clipboard
    subprocess.run(['pbcopy'], input=abs_path.encode(), check=True)

    # Open the folder in Finder and select the file
    subprocess.run(['open', '-R', abs_path])

    # Open Voyant Tools
    webbrowser.open("https://voyant-tools.org/")

    print(f"\nVoyant Tools opened in browser.")
    print(f"File path copied to clipboard: {abs_path}")
    print(f"\nTo upload the text:")
    print(f"  1. Click 'Upload' in Voyant")
    print(f"  2. Drag '{filename}' from the Finder window to Voyant")
    print(f"     OR click 'Choose File' and paste the path (Cmd+Shift+G, then Cmd+V)")


def export_network(model, n_center=20, n_similar=10, output_file='network_data.json'):
    """
    Export network data for visualization.

    Creates a JSON file with nodes and links representing the top content
    words and their most similar words. Uses PCA to compute 2D coordinates
    for meaningful spatial positioning.

    Args:
        model: Trained Word2Vec model
        n_center: Number of top content words to export (default 20)
        n_similar: Number of similar words per center word (default 10)
        output_file: Output JSON file path
    """
    # Find top content words (excluding stopwords)
    center_words = []
    for word in model.wv.index_to_key:
        if word.lower() not in STOPWORDS and len(word) > 2:
            center_words.append(word)
        if len(center_words) >= n_center:
            break

    nodes = []
    links = []
    seen_words = set()

    # Add center nodes with rank
    for rank, word in enumerate(center_words):
        nodes.append({'id': word, 'type': 'center', 'rank': rank})
        seen_words.add(word)

    # Add similar words and links with rank
    for center_word in center_words:
        similar = model.wv.most_similar(center_word, topn=n_similar)
        for rank, (similar_word, similarity) in enumerate(similar):
            # Add node if not seen (mark as 'similar' only if not a center word)
            if similar_word not in seen_words:
                # Check if this similar word is also a center word
                node_type = 'center' if similar_word in center_words else 'similar'
                nodes.append({'id': similar_word, 'type': node_type})
                seen_words.add(similar_word)

            # Add link with rank (0 = most similar)
            links.append({
                'source': center_word,
                'target': similar_word,
                'similarity': round(similarity, 4),
                'rank': rank
            })

    # Compute PCA coordinates for all nodes
    print("Computing PCA coordinates...")
    node_words = [n['id'] for n in nodes]
    vectors = np.array([model.wv[word] for word in node_words])

    # Reduce to 2D with PCA
    pca = PCA(n_components=2)
    coords_2d = pca.fit_transform(vectors)

    # Normalize coordinates to fit in visualization area (0-1000 range)
    coords_min = coords_2d.min(axis=0)
    coords_max = coords_2d.max(axis=0)
    coords_range = coords_max - coords_min
    coords_range[coords_range == 0] = 1  # Avoid division by zero

    normalized_coords = (coords_2d - coords_min) / coords_range
    # Scale to 100-900 range (leaving margin)
    scaled_coords = normalized_coords * 800 + 100

    # Add PCA coordinates to nodes
    for i, node in enumerate(nodes):
        node['px'] = round(float(scaled_coords[i, 0]), 2)
        node['py'] = round(float(scaled_coords[i, 1]), 2)

    # Build similarity lookup for ALL words in vocabulary (for expansion feature)
    similarity_lookup = {}
    pca_lookup = {}

    # Get PCA coordinates for top 500 words
    top_words = model.wv.index_to_key[:500]
    top_vectors = np.array([model.wv[word] for word in top_words])
    top_coords = pca.transform(top_vectors)
    top_normalized = (top_coords - coords_min) / coords_range
    top_scaled = top_normalized * 800 + 100

    for i, word in enumerate(top_words):
        try:
            similar = model.wv.most_similar(word, topn=10)
            similarity_lookup[word] = [
                {'word': w, 'similarity': round(s, 4)}
                for w, s in similar
            ]
            pca_lookup[word] = {
                'px': round(float(top_scaled[i, 0]), 2),
                'py': round(float(top_scaled[i, 1]), 2)
            }
        except:
            pass

    # Report PCA variance explained
    variance_explained = pca.explained_variance_ratio_
    print(f"PCA variance explained: {variance_explained[0]:.1%} + {variance_explained[1]:.1%} = {sum(variance_explained):.1%}")

    data = {
        'nodes': nodes,
        'links': links,
        'maxCenterWords': n_center,
        'maxSimilarWords': n_similar,
        'similarityLookup': similarity_lookup,
        'pcaLookup': pca_lookup,
        'pcaVariance': [round(float(v), 4) for v in variance_explained]
    }

    with open(output_file, 'w') as f:
        json.dump(data, f, indent=2)

    return output_file, len(nodes), len(links)


_network_server = None  # Global to track running server

def launch_network_viz(output_file='network_data.json'):
    """Open the network visualization in a browser."""
    global _network_server

    abs_path = os.path.abspath('network.html')

    if not os.path.exists(abs_path):
        print("Error: network.html not found")
        return

    # Use Python's built-in server
    import threading
    from http.server import HTTPServer, SimpleHTTPRequestHandler

    class QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

    # If server already running, just open browser
    if _network_server is not None:
        try:
            port = _network_server.server_address[1]
            webbrowser.open(f'http://localhost:{port}/network.html')
            print(f"\nNetwork visualization opened in browser.")
            print(f"Server already running on http://localhost:{port}")
            return _network_server
        except:
            _network_server = None

    # Try ports until one works
    for port in range(8000, 8020):
        try:
            server = HTTPServer(('localhost', port), QuietHandler)
            break
        except OSError:
            continue
    else:
        print("Error: Could not find available port (8000-8019)")
        return None

    # Run server in background
    thread = threading.Thread(target=server.serve_forever)
    thread.daemon = True
    thread.start()

    _network_server = server

    # Open browser
    webbrowser.open(f'http://localhost:{port}/network.html')

    print(f"\nNetwork visualization opened in browser.")
    print(f"Server running on http://localhost:{port}")
    print("(Server will stop when you exit the program)")

    return server


def explore_model(model, text_name):
    """Display initial exploration of the Word2Vec model."""
    print("\n" + "="*60)
    print(f"Word2Vec Model: {text_name}")
    print("="*60)
    print(f"Vocabulary size: {len(model.wv)}")
    print(f"Vector dimensions: {model.wv.vector_size}")

    # Show most frequent words in vocabulary
    print("\n" + "-"*60)
    print("Top words in vocabulary (by frequency in training):")
    print("-"*60)

    top_words = model.wv.index_to_key[:20]
    print("  " + ", ".join(top_words))

    return model


def interactive_mode(model, text, text_file):
    """Allow user to query the model interactively."""
    text_name = os.path.basename(text_file)

    print("\n" + "="*60)
    print(f"Interactive Mode: {text_name}")
    print("="*60)
    def show_help():
        print("Commands:")
        print("  similar <word>      - Find similar words")
        print("  analogy <a> <b> <c> - Compute a:b :: c:?")
        print("  vector <word>       - Show word vector (first 10 dims)")
        print("  conc <word>         - Show concordance (word in context)")
        print("  themes [n]          - Discover n themes (default 10)")
        print("  top [n]             - Show top n content words (default 20)")
        print("  voyant              - Open text in Voyant Tools")
        print("  vocab [n]           - Show top n vocabulary words")
        print("  network             - Open interactive network visualization")
        print("  help                - Show this help message")
        print("  quit                - Exit")
        print("-"*60)

    show_help()

    while True:
        try:
            user_input = input("\n> ").strip()
        except EOFError:
            break

        if not user_input:
            continue

        parts = user_input.split()
        cmd = parts[0].lower()

        if cmd == 'quit' or cmd == 'exit':
            print("Goodbye!")
            break
        elif cmd == 'similar' and len(parts) > 1:
            word = parts[1].lower()
            if word in model.wv:
                similar = model.wv.most_similar(word, topn=10)
                print(f"Words similar to '{word}':")
                for w, score in similar:
                    print(f"  {w}: {score:.4f}")
            else:
                print(f"'{word}' not in vocabulary")
        elif cmd == 'analogy' and len(parts) >= 4:
            a, b, c = parts[1].lower(), parts[2].lower(), parts[3].lower()
            if all(w in model.wv for w in [a, b, c]):
                result = model.wv.most_similar(positive=[b, c], negative=[a], topn=5)
                print(f"{a} : {b} :: {c} : ?")
                for word, score in result:
                    print(f"  {word}: {score:.4f}")
            else:
                missing = [w for w in [a, b, c] if w not in model.wv]
                print(f"Words not in vocabulary: {missing}")
        elif cmd == 'vector' and len(parts) > 1:
            word = parts[1].lower()
            if word in model.wv:
                vec = model.wv[word][:10]
                print(f"Vector for '{word}' (first 10 dimensions):")
                print(f"  {vec}")
            else:
                print(f"'{word}' not in vocabulary")
        elif cmd in ('conc', 'concordance') and len(parts) > 1:
            word = parts[1]
            results = concordance(text, word, context_size=10)
            if results:
                print(f"\nConcordance for '{word}' ({len(results)} occurrences):")
                print("-" * 80)
                for line in results[:50]:  # Limit to first 50 results
                    print(line)
                if len(results) > 50:
                    print(f"\n... and {len(results) - 50} more occurrences")
            else:
                print(f"'{word}' not found in text")
        elif cmd == 'themes':
            n = 10  # default
            if len(parts) > 1:
                try:
                    n = int(parts[1])
                except ValueError:
                    print("Invalid number, using default of 10")
            display_themes(model, n_clusters=n)
        elif cmd == 'voyant':
            launch_voyant(text_file)
        elif cmd == 'vocab':
            n = 50  # default
            if len(parts) > 1:
                try:
                    n = int(parts[1])
                except ValueError:
                    pass
            words = model.wv.index_to_key[:n]
            print(f"Top {len(words)} words in vocabulary:")
            for i, w in enumerate(words, 1):
                print(f"  {i:3}. {w}")
        elif cmd == 'network':
            print("Exporting network data...")
            output_file, n_nodes, n_links = export_network(model)
            print(f"Created {output_file} with {n_nodes} nodes and {n_links} links")
            launch_network_viz(output_file)
        elif cmd == 'help':
            show_help()
        elif cmd == 'top':
            n = 20  # default
            if len(parts) > 1:
                try:
                    n = int(parts[1])
                except ValueError:
                    pass
            # Get top content words (excluding stopwords)
            content_words = []
            for word in model.wv.index_to_key:
                if word.lower() not in STOPWORDS and len(word) > 2:
                    content_words.append(word)
                if len(content_words) >= n:
                    break
            print(f"Top {len(content_words)} content words:")
            for i, w in enumerate(content_words, 1):
                print(f"  {i:3}. {w}")
        else:
            print("Unknown command. Type 'help' for commands.")


def get_model_path(text_file):
    """Generate model save path based on text file name."""
    base_name = os.path.splitext(os.path.basename(text_file))[0]
    return f"{base_name}_word2vec.model"


def main():
    print("="*60)
    print("Text Word2Vec Analyzer")
    print("="*60)

    # Select text file(s)
    selection = select_text_file()
    if not selection:
        return

    # Check if multiple files selected
    if isinstance(selection, list):
        # Combine all files
        text_files = selection
        text_name = "combined_corpus"
        model_path = "combined_corpus_word2vec.model"

        print(f"\nLoading and preprocessing {len(text_files)} files...")
        combined_text = ""
        for filepath in text_files:
            filename = os.path.basename(filepath)
            print(f"  - {filename}")
            combined_text += load_text(filepath) + "\n\n"

        text = combined_text
        # For voyant and concordance, use the first file path but store all
        text_file = text_files[0]
    else:
        # Single file
        text_file = selection
        text_name = os.path.basename(text_file)
        model_path = get_model_path(text_file)

        print(f"\nLoading and preprocessing '{text_name}'...")
        text = load_text(text_file)

    sentences = preprocess_for_training(text)
    print(f"Processed {len(sentences)} sentences")

    # Count total words
    total_words = sum(len(s) for s in sentences)
    print(f"Total words: {total_words}")

    print("\nTraining Word2Vec model...")
    model = train_word2vec(sentences)

    # Save the model
    model.save(model_path)
    print(f"Model saved to '{model_path}'")

    # Explore the model
    explore_model(model, text_name)

    # Interactive mode
    interactive_mode(model, text, text_file)


if __name__ == '__main__':
    main()
