#!/usr/bin/env node
/**
 * Word2Vec analysis for text files
 * Place text files in the 'files' directory to analyze them.
 *
 * JavaScript (Node.js) equivalent of texts_word2vec.py
 */

const fs = require('fs');
const path = require('path');
const readline = require('readline');
const http = require('http');
const { spawn, exec } = require('child_process');

const FILES_DIR = 'files';

// Common stopwords to filter out when finding content words
const STOPWORDS = new Set([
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
]);

// Word2Vec model storage
let model = null;
let vocabulary = [];
let wordVectors = {};
let wordIndex = {};
let vectorSize = 100;

/**
 * List all text files in the files directory.
 */
function listTextFiles() {
    if (!fs.existsSync(FILES_DIR)) {
        fs.mkdirSync(FILES_DIR, { recursive: true });
        return [];
    }

    const files = fs.readdirSync(FILES_DIR)
        .filter(f => /\.(txt|text)$/i.test(f))
        .map(f => path.join(FILES_DIR, f))
        .sort();

    return files;
}

/**
 * Format file size for display.
 */
function formatSize(bytes) {
    if (bytes > 1024 * 1024) {
        return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
    } else if (bytes > 1024) {
        return `${(bytes / 1024).toFixed(1)} KB`;
    }
    return `${bytes} bytes`;
}

/**
 * Display available text files and let user select one or all.
 */
async function selectTextFile(rl) {
    const files = listTextFiles();

    if (files.length === 0) {
        console.log(`\nNo text files found in '${FILES_DIR}/' directory.`);
        console.log(`Please add .txt files to the '${FILES_DIR}/' folder and run again.`);
        return null;
    }

    console.log('\n' + '='.repeat(60));
    console.log('Available Text Files');
    console.log('='.repeat(60));

    files.forEach((filepath, i) => {
        const filename = path.basename(filepath);
        const stats = fs.statSync(filepath);
        console.log(`  ${i + 1}. ${filename} (${formatSize(stats.size)})`);
    });

    if (files.length > 1) {
        console.log(`  ${files.length + 1}. ** ALL FILES COMBINED **`);
    }

    console.log('-'.repeat(60));

    const maxChoice = files.length > 1 ? files.length + 1 : files.length;

    while (true) {
        const answer = await question(rl, `Select a file (1-${maxChoice}): `);
        const idx = parseInt(answer) - 1;

        if (idx >= 0 && idx < files.length) {
            return files[idx];
        } else if (files.length > 1 && idx === files.length) {
            return files; // Return all files
        } else {
            console.log(`Please enter a number between 1 and ${maxChoice}`);
        }
    }
}

/**
 * Helper function to prompt for input.
 */
function question(rl, prompt) {
    return new Promise((resolve) => {
        rl.question(prompt, resolve);
    });
}

/**
 * Load text file and return cleaned text.
 */
function loadText(filepath) {
    let text = fs.readFileSync(filepath, 'utf-8');

    // Remove Project Gutenberg header/footer if present
    const startMarker = '*** START OF THE PROJECT GUTENBERG EBOOK';
    const endMarker = '*** END OF THE PROJECT GUTENBERG EBOOK';

    if (text.includes(startMarker)) {
        text = text.split(startMarker)[1];
    }
    if (text.includes(endMarker)) {
        text = text.split(endMarker)[0];
    }

    return text;
}

/**
 * Preprocess text into sentences of words for Word2Vec training.
 */
function preprocessForTraining(text) {
    // Split into sentences
    const sentences = text.split(/[.!?]/);

    // Tokenize and clean each sentence
    const processedSentences = [];
    for (const sentence of sentences) {
        // Lowercase and keep only alphabetic words
        const words = (sentence.toLowerCase().match(/[a-zA-Z]+/g) || [])
            .filter(w => w.length > 2);

        if (words.length > 0) {
            processedSentences.push(words);
        }
    }

    return processedSentences;
}

/**
 * Generate concordance for a word showing context on either side.
 */
function concordance(text, word, contextSize = 10) {
    const words = text.match(/[a-zA-Z]+/g) || [];
    const wordsLower = words.map(w => w.toLowerCase());
    const target = word.toLowerCase();
    const results = [];

    for (let i = 0; i < wordsLower.length; i++) {
        if (wordsLower[i] === target) {
            const start = Math.max(0, i - contextSize);
            const end = Math.min(words.length, i + contextSize + 1);

            const leftWords = words.slice(start, i);
            const keyword = words[i];
            const rightWords = words.slice(i + 1, end);

            const leftContext = leftWords.join(' ');
            const rightContext = rightWords.join(' ');

            // Format with right-aligned left context
            const line = `${leftContext.padStart(50)} [${keyword.toUpperCase()}] ${rightContext}`;
            results.push(line);
        }
    }

    return results;
}

/**
 * Simple Word2Vec implementation using Skip-gram with negative sampling.
 */
class Word2VecModel {
    constructor(options = {}) {
        this.vectorSize = options.vectorSize || 100;
        this.window = options.window || 5;
        this.minCount = options.minCount || 5;
        this.epochs = options.epochs || 10;
        this.learningRate = options.learningRate || 0.025;
        this.negativeSamples = options.negativeSamples || 5;

        this.vocabulary = [];
        this.wordIndex = {};
        this.wordCounts = {};
        this.vectors = null;
        this.contextVectors = null;
        this.samplingTable = [];
    }

    /**
     * Build vocabulary from sentences.
     */
    buildVocabulary(sentences) {
        // Count word frequencies
        const counts = {};
        for (const sentence of sentences) {
            for (const word of sentence) {
                counts[word] = (counts[word] || 0) + 1;
            }
        }

        // Filter by minimum count and sort by frequency
        const filtered = Object.entries(counts)
            .filter(([_, count]) => count >= this.minCount)
            .sort((a, b) => b[1] - a[1]);

        this.vocabulary = filtered.map(([word]) => word);
        this.wordCounts = {};
        this.wordIndex = {};

        filtered.forEach(([word, count], i) => {
            this.wordIndex[word] = i;
            this.wordCounts[word] = count;
        });

        // Build sampling table for negative sampling (word^0.75 distribution)
        this.buildSamplingTable();

        return this.vocabulary.length;
    }

    buildSamplingTable() {
        const tableSize = 1e6;
        this.samplingTable = new Array(Math.floor(tableSize));

        // Calculate powered frequencies
        let trainWordsPow = 0;
        const powCounts = [];
        for (const word of this.vocabulary) {
            const pow = Math.pow(this.wordCounts[word], 0.75);
            powCounts.push(pow);
            trainWordsPow += pow;
        }

        // Fill sampling table
        let i = 0;
        let d1 = powCounts[0] / trainWordsPow;
        for (let a = 0; a < tableSize; a++) {
            this.samplingTable[a] = i;
            if (a / tableSize > d1) {
                i++;
                if (i < this.vocabulary.length) {
                    d1 += powCounts[i] / trainWordsPow;
                }
            }
        }
    }

    /**
     * Initialize random vectors.
     */
    initializeVectors() {
        const vocabSize = this.vocabulary.length;

        // Initialize with small random values
        this.vectors = [];
        this.contextVectors = [];

        for (let i = 0; i < vocabSize; i++) {
            this.vectors.push(this.randomVector());
            this.contextVectors.push(new Array(this.vectorSize).fill(0));
        }
    }

    randomVector() {
        const vec = [];
        for (let i = 0; i < this.vectorSize; i++) {
            vec.push((Math.random() - 0.5) / this.vectorSize);
        }
        return vec;
    }

    /**
     * Get a random negative sample.
     */
    getNegativeSample(excludeIndex) {
        let sample;
        do {
            const idx = Math.floor(Math.random() * this.samplingTable.length);
            sample = this.samplingTable[idx];
        } while (sample === excludeIndex);
        return sample;
    }

    /**
     * Sigmoid function.
     */
    sigmoid(x) {
        if (x > 6) return 1;
        if (x < -6) return 0;
        return 1 / (1 + Math.exp(-x));
    }

    /**
     * Train the model on sentences.
     */
    train(sentences, progressCallback = null) {
        // Build vocabulary
        const vocabSize = this.buildVocabulary(sentences);
        console.log(`Vocabulary size: ${vocabSize}`);

        // Initialize vectors
        this.initializeVectors();

        // Training loop
        let totalWords = 0;
        const trainSentences = sentences.filter(s =>
            s.some(w => this.wordIndex[w] !== undefined)
        );

        for (let epoch = 0; epoch < this.epochs; epoch++) {
            let wordsProcessed = 0;
            const startTime = Date.now();

            // Shuffle sentences for each epoch
            const shuffled = [...trainSentences].sort(() => Math.random() - 0.5);

            for (const sentence of shuffled) {
                const wordIndices = sentence
                    .map(w => this.wordIndex[w])
                    .filter(idx => idx !== undefined);

                for (let pos = 0; pos < wordIndices.length; pos++) {
                    const wordIdx = wordIndices[pos];

                    // Dynamic window size
                    const windowSize = 1 + Math.floor(Math.random() * this.window);

                    // Context window
                    for (let j = -windowSize; j <= windowSize; j++) {
                        if (j === 0) continue;
                        const contextPos = pos + j;
                        if (contextPos < 0 || contextPos >= wordIndices.length) continue;

                        const contextIdx = wordIndices[contextPos];
                        this.trainPair(wordIdx, contextIdx);
                    }

                    wordsProcessed++;
                    totalWords++;
                }
            }

            const elapsed = (Date.now() - startTime) / 1000;
            const rate = Math.round(wordsProcessed / elapsed);
            if (progressCallback) {
                progressCallback(epoch + 1, this.epochs, rate);
            } else {
                process.stdout.write(`\rEpoch ${epoch + 1}/${this.epochs} - ${rate} words/sec`);
            }
        }
        console.log('');

        // Normalize vectors
        this.normalizeVectors();
    }

    /**
     * Train on a single word-context pair using negative sampling.
     */
    trainPair(wordIdx, contextIdx) {
        const wordVec = this.vectors[wordIdx];
        const neu1e = new Array(this.vectorSize).fill(0);

        // Positive sample
        const contextVec = this.contextVectors[contextIdx];
        let dot = 0;
        for (let i = 0; i < this.vectorSize; i++) {
            dot += wordVec[i] * contextVec[i];
        }
        const sig = this.sigmoid(dot);
        const g = (1 - sig) * this.learningRate;

        for (let i = 0; i < this.vectorSize; i++) {
            neu1e[i] += g * contextVec[i];
            contextVec[i] += g * wordVec[i];
        }

        // Negative samples
        for (let k = 0; k < this.negativeSamples; k++) {
            const negIdx = this.getNegativeSample(contextIdx);
            const negVec = this.contextVectors[negIdx];

            let negDot = 0;
            for (let i = 0; i < this.vectorSize; i++) {
                negDot += wordVec[i] * negVec[i];
            }
            const negSig = this.sigmoid(negDot);
            const negG = -negSig * this.learningRate;

            for (let i = 0; i < this.vectorSize; i++) {
                neu1e[i] += negG * negVec[i];
                negVec[i] += negG * wordVec[i];
            }
        }

        // Update word vector
        for (let i = 0; i < this.vectorSize; i++) {
            wordVec[i] += neu1e[i];
        }
    }

    /**
     * Normalize all vectors to unit length.
     */
    normalizeVectors() {
        for (let i = 0; i < this.vectors.length; i++) {
            const vec = this.vectors[i];
            let norm = 0;
            for (const v of vec) {
                norm += v * v;
            }
            norm = Math.sqrt(norm);
            if (norm > 0) {
                for (let j = 0; j < vec.length; j++) {
                    vec[j] /= norm;
                }
            }
        }
    }

    /**
     * Get vector for a word.
     */
    getVector(word) {
        const idx = this.wordIndex[word.toLowerCase()];
        if (idx === undefined) return null;
        return this.vectors[idx];
    }

    /**
     * Calculate cosine similarity between two vectors.
     */
    cosineSimilarity(vec1, vec2) {
        let dot = 0, norm1 = 0, norm2 = 0;
        for (let i = 0; i < vec1.length; i++) {
            dot += vec1[i] * vec2[i];
            norm1 += vec1[i] * vec1[i];
            norm2 += vec2[i] * vec2[i];
        }
        return dot / (Math.sqrt(norm1) * Math.sqrt(norm2));
    }

    /**
     * Find most similar words to a given word.
     */
    mostSimilar(word, topN = 10) {
        const targetVec = this.getVector(word);
        if (!targetVec) return null;

        const similarities = [];
        for (let i = 0; i < this.vocabulary.length; i++) {
            const w = this.vocabulary[i];
            if (w.toLowerCase() === word.toLowerCase()) continue;

            const sim = this.cosineSimilarity(targetVec, this.vectors[i]);
            similarities.push({ word: w, similarity: sim });
        }

        return similarities
            .sort((a, b) => b.similarity - a.similarity)
            .slice(0, topN);
    }

    /**
     * Compute word analogy: a is to b as c is to ?
     */
    analogy(wordA, wordB, wordC, topN = 5) {
        const vecA = this.getVector(wordA);
        const vecB = this.getVector(wordB);
        const vecC = this.getVector(wordC);

        if (!vecA || !vecB || !vecC) {
            return null;
        }

        // result = b - a + c
        const resultVec = [];
        for (let i = 0; i < this.vectorSize; i++) {
            resultVec.push(vecB[i] - vecA[i] + vecC[i]);
        }

        // Normalize
        let norm = 0;
        for (const v of resultVec) norm += v * v;
        norm = Math.sqrt(norm);
        for (let i = 0; i < resultVec.length; i++) {
            resultVec[i] /= norm;
        }

        // Find most similar, excluding input words
        const excludeWords = new Set([wordA, wordB, wordC].map(w => w.toLowerCase()));
        const similarities = [];

        for (let i = 0; i < this.vocabulary.length; i++) {
            const w = this.vocabulary[i];
            if (excludeWords.has(w.toLowerCase())) continue;

            const sim = this.cosineSimilarity(resultVec, this.vectors[i]);
            similarities.push({ word: w, similarity: sim });
        }

        return similarities
            .sort((a, b) => b.similarity - a.similarity)
            .slice(0, topN);
    }

    /**
     * Check if a word is in the vocabulary.
     */
    hasWord(word) {
        return this.wordIndex[word.toLowerCase()] !== undefined;
    }

    /**
     * Save model to JSON file.
     */
    save(filepath) {
        const data = {
            vectorSize: this.vectorSize,
            window: this.window,
            minCount: this.minCount,
            vocabulary: this.vocabulary,
            vectors: this.vectors,
            wordCounts: this.wordCounts
        };
        fs.writeFileSync(filepath, JSON.stringify(data));
    }

    /**
     * Load model from JSON file.
     */
    load(filepath) {
        const data = JSON.parse(fs.readFileSync(filepath, 'utf-8'));
        this.vectorSize = data.vectorSize;
        this.window = data.window;
        this.minCount = data.minCount;
        this.vocabulary = data.vocabulary;
        this.vectors = data.vectors;
        this.wordCounts = data.wordCounts;

        // Rebuild word index
        this.wordIndex = {};
        this.vocabulary.forEach((word, i) => {
            this.wordIndex[word] = i;
        });
    }
}

/**
 * Simple K-means clustering implementation.
 */
function kMeans(vectors, k, maxIterations = 100) {
    const n = vectors.length;
    const dim = vectors[0].length;

    // Initialize centroids randomly
    const indices = [];
    while (indices.length < k) {
        const idx = Math.floor(Math.random() * n);
        if (!indices.includes(idx)) indices.push(idx);
    }
    let centroids = indices.map(i => [...vectors[i]]);

    let labels = new Array(n);

    for (let iter = 0; iter < maxIterations; iter++) {
        // Assign points to nearest centroid
        const newLabels = vectors.map(vec => {
            let minDist = Infinity;
            let minLabel = 0;
            for (let c = 0; c < k; c++) {
                let dist = 0;
                for (let d = 0; d < dim; d++) {
                    dist += Math.pow(vec[d] - centroids[c][d], 2);
                }
                if (dist < minDist) {
                    minDist = dist;
                    minLabel = c;
                }
            }
            return minLabel;
        });

        // Check for convergence
        let changed = false;
        for (let i = 0; i < n; i++) {
            if (labels[i] !== newLabels[i]) {
                changed = true;
                break;
            }
        }
        labels = newLabels;

        if (!changed) break;

        // Update centroids
        const newCentroids = Array.from({ length: k }, () => ({
            sum: new Array(dim).fill(0),
            count: 0
        }));

        for (let i = 0; i < n; i++) {
            const c = labels[i];
            newCentroids[c].count++;
            for (let d = 0; d < dim; d++) {
                newCentroids[c].sum[d] += vectors[i][d];
            }
        }

        centroids = newCentroids.map(c => {
            if (c.count === 0) return new Array(dim).fill(0);
            return c.sum.map(s => s / c.count);
        });
    }

    return { labels, centroids };
}

/**
 * Simple PCA implementation.
 */
function pca2D(vectors) {
    const n = vectors.length;
    const dim = vectors[0].length;

    // Center the data
    const mean = new Array(dim).fill(0);
    for (const vec of vectors) {
        for (let i = 0; i < dim; i++) {
            mean[i] += vec[i];
        }
    }
    for (let i = 0; i < dim; i++) {
        mean[i] /= n;
    }

    const centered = vectors.map(vec => vec.map((v, i) => v - mean[i]));

    // Compute covariance matrix (simplified: use power iteration for top 2 eigenvectors)
    function matVecMul(vecs, v) {
        const result = new Array(dim).fill(0);
        for (const vec of vecs) {
            let dot = 0;
            for (let i = 0; i < dim; i++) dot += vec[i] * v[i];
            for (let i = 0; i < dim; i++) result[i] += vec[i] * dot;
        }
        return result;
    }

    function normalize(v) {
        let norm = 0;
        for (const x of v) norm += x * x;
        norm = Math.sqrt(norm);
        return v.map(x => x / norm);
    }

    // Power iteration for first eigenvector
    let v1 = normalize(Array.from({ length: dim }, () => Math.random() - 0.5));
    for (let i = 0; i < 50; i++) {
        v1 = normalize(matVecMul(centered, v1));
    }

    // Deflate and find second eigenvector
    const deflated = centered.map(vec => {
        let dot = 0;
        for (let i = 0; i < dim; i++) dot += vec[i] * v1[i];
        return vec.map((v, i) => v - dot * v1[i]);
    });

    let v2 = normalize(Array.from({ length: dim }, () => Math.random() - 0.5));
    for (let i = 0; i < 50; i++) {
        v2 = normalize(matVecMul(deflated, v2));
    }

    // Project onto 2D
    const coords = vectors.map(vec => {
        let x = 0, y = 0;
        for (let i = 0; i < dim; i++) {
            x += (vec[i] - mean[i]) * v1[i];
            y += (vec[i] - mean[i]) * v2[i];
        }
        return [x, y];
    });

    return coords;
}

/**
 * Cluster word vectors to discover themes.
 */
function clusterThemes(model, nClusters = 10, topWords = 15) {
    const words = model.vocabulary;
    const vectors = model.vectors;

    const { labels, centroids } = kMeans(vectors, nClusters);

    // Group words by cluster
    const clusters = {};
    for (let i = 0; i < words.length; i++) {
        const label = labels[i];
        if (!clusters[label]) clusters[label] = [];
        clusters[label].push({ word: words[i], idx: i });
    }

    // For each cluster, find words closest to centroid
    const themedClusters = {};
    for (let clusterId = 0; clusterId < nClusters; clusterId++) {
        const centroid = centroids[clusterId];
        const clusterItems = clusters[clusterId] || [];

        const distances = clusterItems.map(item => {
            const vec = vectors[item.idx];
            let dist = 0;
            for (let i = 0; i < vec.length; i++) {
                dist += Math.pow(vec[i] - centroid[i], 2);
            }
            return { word: item.word, dist: Math.sqrt(dist) };
        });

        distances.sort((a, b) => a.dist - b.dist);
        themedClusters[clusterId] = distances.slice(0, topWords).map(d => d.word);
    }

    return themedClusters;
}

/**
 * Display discovered themes from word vector clustering.
 */
function displayThemes(model, nClusters = 10) {
    console.log('\n' + '='.repeat(60));
    console.log(`Discovered Themes (${nClusters} clusters)`);
    console.log('='.repeat(60));

    const clusters = clusterThemes(model, nClusters);

    for (const clusterId of Object.keys(clusters).sort((a, b) => a - b)) {
        const words = clusters[clusterId];
        console.log(`\nTheme ${parseInt(clusterId) + 1}:`);
        console.log('  ' + words.join(', '));
    }

    return clusters;
}

/**
 * Launch Voyant Tools with the text file.
 */
function launchVoyant(textFile) {
    const absPath = path.resolve(textFile);
    const filename = path.basename(absPath);

    // Copy to clipboard (macOS)
    try {
        const pbcopy = spawn('pbcopy');
        pbcopy.stdin.write(absPath);
        pbcopy.stdin.end();
    } catch (e) {
        // Clipboard copy may not work on all systems
    }

    // Open folder in Finder (macOS)
    try {
        spawn('open', ['-R', absPath]);
    } catch (e) {
        // May not work on all systems
    }

    // Open Voyant Tools
    const open = process.platform === 'darwin' ? 'open' :
                 process.platform === 'win32' ? 'start' : 'xdg-open';
    spawn(open, ['https://voyant-tools.org/']);

    console.log(`\nVoyant Tools opened in browser.`);
    console.log(`File path copied to clipboard: ${absPath}`);
    console.log(`\nTo upload the text:`);
    console.log(`  1. Click 'Upload' in Voyant`);
    console.log(`  2. Drag '${filename}' from the Finder window to Voyant`);
    console.log(`     OR click 'Choose File' and paste the path (Cmd+Shift+G, then Cmd+V)`);
}

/**
 * Export network data for visualization.
 */
function exportNetwork(model, nCenter = 20, nSimilar = 10, outputFile = 'network_data.json') {
    // Find top content words (excluding stopwords)
    const centerWords = [];
    for (const word of model.vocabulary) {
        if (!STOPWORDS.has(word.toLowerCase()) && word.length > 2) {
            centerWords.push(word);
        }
        if (centerWords.length >= nCenter) break;
    }

    const nodes = [];
    const links = [];
    const seenWords = new Set();

    // Add center nodes with rank
    centerWords.forEach((word, rank) => {
        nodes.push({ id: word, type: 'center', rank });
        seenWords.add(word);
    });

    // Add similar words and links with rank
    for (const centerWord of centerWords) {
        const similar = model.mostSimilar(centerWord, nSimilar);
        if (!similar) continue;

        similar.forEach((item, rank) => {
            if (!seenWords.has(item.word)) {
                const nodeType = centerWords.includes(item.word) ? 'center' : 'similar';
                nodes.push({ id: item.word, type: nodeType });
                seenWords.add(item.word);
            }

            links.push({
                source: centerWord,
                target: item.word,
                similarity: Math.round(item.similarity * 10000) / 10000,
                rank
            });
        });
    }

    // Compute PCA coordinates for all nodes
    console.log('Computing PCA coordinates...');
    const nodeWords = nodes.map(n => n.id);
    const vectors = nodeWords.map(w => model.getVector(w));
    const coords2D = pca2D(vectors);

    // Normalize coordinates to fit in visualization area
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const [x, y] of coords2D) {
        minX = Math.min(minX, x);
        maxX = Math.max(maxX, x);
        minY = Math.min(minY, y);
        maxY = Math.max(maxY, y);
    }

    const rangeX = maxX - minX || 1;
    const rangeY = maxY - minY || 1;

    // Add PCA coordinates to nodes
    nodes.forEach((node, i) => {
        node.px = Math.round(((coords2D[i][0] - minX) / rangeX) * 800 + 100);
        node.py = Math.round(((coords2D[i][1] - minY) / rangeY) * 800 + 100);
    });

    // Build similarity lookup for expansion feature
    const similarityLookup = {};
    const pcaLookup = {};

    const topWords = model.vocabulary.slice(0, 500);
    const topVectors = topWords.map(w => model.getVector(w));
    const topCoords = pca2D(topVectors);

    let tMinX = Infinity, tMaxX = -Infinity, tMinY = Infinity, tMaxY = -Infinity;
    for (const [x, y] of topCoords) {
        tMinX = Math.min(tMinX, x);
        tMaxX = Math.max(tMaxX, x);
        tMinY = Math.min(tMinY, y);
        tMaxY = Math.max(tMaxY, y);
    }
    const tRangeX = tMaxX - tMinX || 1;
    const tRangeY = tMaxY - tMinY || 1;

    topWords.forEach((word, i) => {
        const similar = model.mostSimilar(word, 10);
        if (similar) {
            similarityLookup[word] = similar.map(s => ({
                word: s.word,
                similarity: Math.round(s.similarity * 10000) / 10000
            }));
        }
        pcaLookup[word] = {
            px: Math.round(((topCoords[i][0] - tMinX) / tRangeX) * 800 + 100),
            py: Math.round(((topCoords[i][1] - tMinY) / tRangeY) * 800 + 100)
        };
    });

    const data = {
        nodes,
        links,
        maxCenterWords: nCenter,
        maxSimilarWords: nSimilar,
        similarityLookup,
        pcaLookup,
        pcaVariance: [0.3, 0.2] // Approximate values
    };

    fs.writeFileSync(outputFile, JSON.stringify(data, null, 2));
    return { outputFile, nNodes: nodes.length, nLinks: links.length };
}

let networkServer = null;

/**
 * Launch the network visualization in a browser.
 */
function launchNetworkViz(outputFile = 'network_data.json') {
    const absPath = path.resolve('network.html');

    if (!fs.existsSync(absPath)) {
        console.log('Error: network.html not found');
        return;
    }

    // If server already running, just open browser
    if (networkServer) {
        const open = process.platform === 'darwin' ? 'open' :
                     process.platform === 'win32' ? 'start' : 'xdg-open';
        spawn(open, [`http://localhost:${networkServer.address().port}/network.html`]);
        console.log(`\nNetwork visualization opened in browser.`);
        return;
    }

    // Try ports until one works
    const tryPort = (port) => {
        const server = http.createServer((req, res) => {
            let filePath = '.' + req.url;
            if (filePath === './') filePath = './network.html';

            const extname = path.extname(filePath);
            const contentTypes = {
                '.html': 'text/html',
                '.js': 'text/javascript',
                '.json': 'application/json',
                '.css': 'text/css'
            };
            const contentType = contentTypes[extname] || 'application/octet-stream';

            fs.readFile(filePath, (err, content) => {
                if (err) {
                    res.writeHead(404);
                    res.end('Not found');
                } else {
                    res.writeHead(200, { 'Content-Type': contentType });
                    res.end(content);
                }
            });
        });

        server.on('error', () => {
            if (port < 8020) {
                tryPort(port + 1);
            } else {
                console.log('Error: Could not find available port (8000-8019)');
            }
        });

        server.listen(port, 'localhost', () => {
            networkServer = server;
            const open = process.platform === 'darwin' ? 'open' :
                         process.platform === 'win32' ? 'start' : 'xdg-open';
            spawn(open, [`http://localhost:${port}/network.html`]);

            console.log(`\nNetwork visualization opened in browser.`);
            console.log(`Server running on http://localhost:${port}`);
            console.log('(Server will stop when you exit the program)');
        });
    };

    tryPort(8000);
}

/**
 * Display initial exploration of the Word2Vec model.
 */
function exploreModel(model, textName) {
    console.log('\n' + '='.repeat(60));
    console.log(`Word2Vec Model: ${textName}`);
    console.log('='.repeat(60));
    console.log(`Vocabulary size: ${model.vocabulary.length}`);
    console.log(`Vector dimensions: ${model.vectorSize}`);

    console.log('\n' + '-'.repeat(60));
    console.log('Top words in vocabulary (by frequency in training):');
    console.log('-'.repeat(60));

    const topWords = model.vocabulary.slice(0, 20);
    console.log('  ' + topWords.join(', '));
}

/**
 * Show help for interactive mode.
 */
function showHelp() {
    console.log('Commands:');
    console.log('  similar <word>      - Find similar words');
    console.log('  analogy <a> <b> <c> - Compute a:b :: c:?');
    console.log('  vector <word>       - Show word vector (first 10 dims)');
    console.log('  conc <word>         - Show concordance (word in context)');
    console.log('  themes [n]          - Discover n themes (default 10)');
    console.log('  top [n]             - Show top n content words (default 20)');
    console.log('  voyant              - Open text in Voyant Tools');
    console.log('  vocab [n]           - Show top n vocabulary words');
    console.log('  network             - Open interactive network visualization');
    console.log('  help                - Show this help message');
    console.log('  quit                - Exit');
    console.log('-'.repeat(60));
}

/**
 * Interactive mode for querying the model.
 */
async function interactiveMode(model, text, textFile, rl) {
    const textName = path.basename(textFile);

    console.log('\n' + '='.repeat(60));
    console.log(`Interactive Mode: ${textName}`);
    console.log('='.repeat(60));
    showHelp();

    while (true) {
        const userInput = await question(rl, '\n> ');
        if (!userInput.trim()) continue;

        const parts = userInput.trim().split(/\s+/);
        const cmd = parts[0].toLowerCase();

        if (cmd === 'quit' || cmd === 'exit') {
            console.log('Goodbye!');
            break;
        } else if (cmd === 'similar' && parts.length > 1) {
            const word = parts[1].toLowerCase();
            if (model.hasWord(word)) {
                const similar = model.mostSimilar(word, 10);
                console.log(`Words similar to '${word}':`);
                for (const { word: w, similarity } of similar) {
                    console.log(`  ${w}: ${similarity.toFixed(4)}`);
                }
            } else {
                console.log(`'${word}' not in vocabulary`);
            }
        } else if (cmd === 'analogy' && parts.length >= 4) {
            const [a, b, c] = [parts[1], parts[2], parts[3]].map(w => w.toLowerCase());
            if ([a, b, c].every(w => model.hasWord(w))) {
                const result = model.analogy(a, b, c, 5);
                console.log(`${a} : ${b} :: ${c} : ?`);
                for (const { word, similarity } of result) {
                    console.log(`  ${word}: ${similarity.toFixed(4)}`);
                }
            } else {
                const missing = [a, b, c].filter(w => !model.hasWord(w));
                console.log(`Words not in vocabulary: ${missing.join(', ')}`);
            }
        } else if (cmd === 'vector' && parts.length > 1) {
            const word = parts[1].toLowerCase();
            if (model.hasWord(word)) {
                const vec = model.getVector(word).slice(0, 10);
                console.log(`Vector for '${word}' (first 10 dimensions):`);
                console.log(`  [${vec.map(v => v.toFixed(4)).join(', ')}]`);
            } else {
                console.log(`'${word}' not in vocabulary`);
            }
        } else if ((cmd === 'conc' || cmd === 'concordance') && parts.length > 1) {
            const word = parts[1];
            const results = concordance(text, word, 10);
            if (results.length > 0) {
                console.log(`\nConcordance for '${word}' (${results.length} occurrences):`);
                console.log('-'.repeat(80));
                const limit = Math.min(50, results.length);
                for (let i = 0; i < limit; i++) {
                    console.log(results[i]);
                }
                if (results.length > 50) {
                    console.log(`\n... and ${results.length - 50} more occurrences`);
                }
            } else {
                console.log(`'${word}' not found in text`);
            }
        } else if (cmd === 'themes') {
            let n = 10;
            if (parts.length > 1) {
                const parsed = parseInt(parts[1]);
                if (!isNaN(parsed)) n = parsed;
            }
            displayThemes(model, n);
        } else if (cmd === 'voyant') {
            launchVoyant(textFile);
        } else if (cmd === 'vocab') {
            let n = 50;
            if (parts.length > 1) {
                const parsed = parseInt(parts[1]);
                if (!isNaN(parsed)) n = parsed;
            }
            const words = model.vocabulary.slice(0, n);
            console.log(`Top ${words.length} words in vocabulary:`);
            words.forEach((w, i) => {
                console.log(`  ${String(i + 1).padStart(3)}. ${w}`);
            });
        } else if (cmd === 'network') {
            console.log('Exporting network data...');
            const { outputFile, nNodes, nLinks } = exportNetwork(model);
            console.log(`Created ${outputFile} with ${nNodes} nodes and ${nLinks} links`);
            launchNetworkViz(outputFile);
        } else if (cmd === 'help') {
            showHelp();
        } else if (cmd === 'top') {
            let n = 20;
            if (parts.length > 1) {
                const parsed = parseInt(parts[1]);
                if (!isNaN(parsed)) n = parsed;
            }
            // Get top content words (excluding stopwords)
            const contentWords = [];
            for (const word of model.vocabulary) {
                if (!STOPWORDS.has(word.toLowerCase()) && word.length > 2) {
                    contentWords.push(word);
                }
                if (contentWords.length >= n) break;
            }
            console.log(`Top ${contentWords.length} content words:`);
            contentWords.forEach((w, i) => {
                console.log(`  ${String(i + 1).padStart(3)}. ${w}`);
            });
        } else {
            console.log("Unknown command. Type 'help' for commands.");
        }
    }
}

/**
 * Get model save path based on text file name.
 */
function getModelPath(textFile) {
    const baseName = path.basename(textFile, path.extname(textFile));
    return `${baseName}_word2vec.json`;
}

/**
 * Main function.
 */
async function main() {
    const rl = readline.createInterface({
        input: process.stdin,
        output: process.stdout
    });

    console.log('='.repeat(60));
    console.log('Text Word2Vec Analyzer (JavaScript)');
    console.log('='.repeat(60));

    // Select text file(s)
    const selection = await selectTextFile(rl);
    if (!selection) {
        rl.close();
        return;
    }

    let text, textFile, textName, modelPath;

    // Check if multiple files selected
    if (Array.isArray(selection)) {
        const textFiles = selection;
        textName = 'combined_corpus';
        modelPath = 'combined_corpus_word2vec.json';

        console.log(`\nLoading and preprocessing ${textFiles.length} files...`);
        text = '';
        for (const filepath of textFiles) {
            console.log(`  - ${path.basename(filepath)}`);
            text += loadText(filepath) + '\n\n';
        }
        textFile = textFiles[0];
    } else {
        textFile = selection;
        textName = path.basename(textFile);
        modelPath = getModelPath(textFile);

        console.log(`\nLoading and preprocessing '${textName}'...`);
        text = loadText(textFile);
    }

    const sentences = preprocessForTraining(text);
    console.log(`Processed ${sentences.length} sentences`);

    const totalWords = sentences.reduce((sum, s) => sum + s.length, 0);
    console.log(`Total words: ${totalWords}`);

    console.log('\nTraining Word2Vec model...');
    const model = new Word2VecModel({
        vectorSize: 100,
        window: 5,
        minCount: 5,
        epochs: 10
    });
    model.train(sentences);

    // Save the model
    model.save(modelPath);
    console.log(`Model saved to '${modelPath}'`);

    // Explore the model
    exploreModel(model, textName);

    // Interactive mode
    await interactiveMode(model, text, textFile, rl);

    rl.close();
    if (networkServer) {
        networkServer.close();
    }
    process.exit(0);
}

main().catch(console.error);
