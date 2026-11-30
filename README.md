# Lab 3 - Embedding, Clustering, and Vectorization Workshop

**Author:** Ricardo Mohammed (7500382)  
**Course:** PROG8245 - Machine Learning Programming  
**Instructor:** Umer Abdullah  
**Date:** November 29, 2026

## About This Lab

This lab builds an NLP pipeline on a small custom knowledge corpus about Artificial Intelligence and Machine Learning, then trains and compares two word embedding approaches:

- **Word2Vec** (predictive, local context): trained with `gensim` using the Skip-gram architecture.
- **GloVe** (count-based, global context): built from a word-word co-occurrence matrix and trained with stochastic gradient descent.

The notebook covers:

1. **Document collection and normalization:** a 5-sentence AI/ML corpus, lowercased, punctuation removed, tokenized, and stopwords removed.
2. **Word2Vec:** training, inspecting a word vector, and finding the most similar words.
3. **GloVe:** a from-scratch implementation, followed by the same inspection.
4. **Comparison:** a table contrasting Word2Vec and GloVe in the context of this corpus.
5. **Talking points:** coding issues encountered during implementation.

## Dataset

The corpus is 5 original sentences about AI and machine learning, written by the author and included directly in the notebook. No external dataset was used, so there is no dataset link or license.

## Note: GloVe Was Created From Scratch

`glove-python-binary` could not be installed in my environment, so GloVe is **not** imported from a library. It is implemented from scratch in NumPy (the `SimpleGlove` class in the notebook). It builds a distance-weighted co-occurrence matrix, applies the GloVe weighting function, and minimizes the GloVe objective (Pennington et al., 2014) with SGD. The final word vectors are the average of the two learned matrices, W and C.

## Installation

Requires **Python 3.12**.

**Windows (PowerShell):**

```powershell
py -3.12 -m venv .venv312
.venv312\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python3.12 -m venv .venv312
source .venv312/bin/activate
pip install -r requirements.txt
```

Then register the environment as a Jupyter kernel and open the notebook:

```bash
python -m ipykernel install --user --name .venv312
jupyter notebook EmbeddingClusteringVectorizationWorkshop.ipynb
```

The notebook downloads the required NLTK data (`punkt`, `punkt_tab`, `stopwords`) the first time it runs.

## Summary of Talking Points

1. **Library compatibility:** `glove-python-binary` would not install, so GloVe was written in NumPy. The trade-off is that it is slower and uses plain SGD, whereas the original GloVe uses AdaGrad.
2. **GloVe weighting function:** with the default `x_max=100`, the largest co-occurrence value in this corpus is 1.0, so every weight was about 0.03 or lower. Gradients were tiny and the vectors barely moved from their random initialization. Lowering `x_max` to 2 and training for 200 epochs fixed this.
3. **Tiny corpus:** five sentences are not enough for either model to learn real semantics. Word2Vec's nearest neighbours are mostly noise, and GloVe essentially memorizes the co-occurrence counts.
4. **Reproducibility:** Word2Vec results varied between runs until `seed=42` and `workers=1` were set, because multithreaded training is non-deterministic.
5. **Default epochs:** gensim's default of 5 epochs is far too low for a corpus this size, so it was raised to 100.
6. **NLTK resources:** newer NLTK versions need `punkt_tab` as well as `punkt` for `word_tokenize`.
7. **Preprocessing choice:** removing stopwords reduces noise but also changes the context windows, since words that were three apart may become adjacent.

## Repository Contents

- `EmbeddingClusteringVectorizationWorkshop.ipynb`: the lab notebook
- `requirements.txt`: Python dependencies
- `README.md`: this file

## AI Disclosure

AI assistance (Claude, by Anthropic) was used in this assignment. It was used to review the notebook against the lab requirements, suggest code and parameter fixes, draft markdown explanations and talking points, and write this README. I reviewed and ran the code and am responsible for the submitted work.
