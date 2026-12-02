# Lab 3 - Embedding, Clustering, and Vectorization Workshop

**Author:** Ricardo Mohammed (7500382)  
**Course:** PROG8245 - Machine Learning Programming  
**Instructor:** Umer Abdullah  
**Date:** December 2, 2026

## About This Lab

This lab builds an NLP pipeline on a real book-length corpus, *On the Origin of Species* by Charles Darwin, then trains and compares two word embedding approaches:

- **Word2Vec** (predictive, local context): trained with `gensim` using both Skip-gram and CBOW.
- **GloVe** (count-based, global context): built from a word-word co-occurrence matrix and trained with mini-batch AdaGrad.

The notebook covers:

1. **Document collection and normalization:** loading the book, trimming it to Darwin's own text, removing scan artefacts, then sentence splitting, lowercasing, punctuation and stopword removal, and tokenization.
2. **Word2Vec:** Skip-gram and CBOW training, inspecting a word vector, and finding the most similar words.
3. **GloVe:** a from-scratch implementation, followed by the same inspection.
4. **Comparison:** nearest neighbours for the same probe words across all three models, and a table contrasting Word2Vec and GloVe on this corpus.
5. **Talking points:** coding issues encountered during implementation.

## Dataset

- **Text:** *On the Origin of Species* by Charles Darwin, plain-text scan of the 1909 Harvard Classics edition (P. F. Collier & Son).
- **Link:** *(paste the URL where you downloaded the .txt)*
- **License:** public domain, so redistribution is allowed.
- **Included in this repo:** `data/origin_of_species.txt` (about 1.5 MB) is committed in the repo, so the notebook runs without any download. The notebook loads it with `BOOK_PATH = "../data/origin_of_species.txt"`, so run it from inside the `notebooks/` folder.
- **Size:** about 1.5M characters in the raw file and about 1.15M after cleaning, which gives roughly 5,000 sentences and about 100k tokens after stopword removal.
- **Cleaning:** the notebook keeps only Darwin's text (from the Introduction to the last sentence of Chapter XV) and removes the editorial front matter, glossary, index, running heads, signature marks and line-break hyphenation.
- **Why this dataset:** a real, single-topic scientific text large enough for Word2Vec and GloVe to learn word relationships, unlike a 5-sentence corpus.

## Note: GloVe Was Created From Scratch

`glove-python-binary` could not be installed in my environment, so GloVe is **not** imported from a library. It is implemented from scratch in NumPy (the `SimpleGlove` class in the notebook). It builds a distance-weighted co-occurrence matrix, applies the GloVe weighting function, and minimizes the GloVe objective (Pennington et al., 2014) with mini-batch AdaGrad. The final word vectors are the average of the two learned matrices, W and C.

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
jupyter notebook notebooks/EmbeddingClusteringVectorizationWorkshop.ipynb
```

The notebook downloads the required NLTK data (`punkt`, `punkt_tab`, `stopwords`) the first time it runs.

## Summary of Talking Points

1. **Library compatibility:** `glove-python-binary` would not install, so GloVe was written in NumPy. The trade-off is that it is slower than the C original and uses mini-batch AdaGrad instead of per-pair updates.
2. **Pure-Python SGD does not scale:** the first GloVe version looped over every non-zero pair one at a time. That was fine for 5 sentences but too slow for a full book, so the training loop now works on mini-batches with vectorised NumPy operations. `np.add.at` is needed because the same word can appear several times in one batch, and ordinary fancy-index assignment would silently drop those repeated updates.
3. **GloVe's `x_max`:** the paper's default of 100 assumes a huge corpus. With small co-occurrence counts every weight is near zero, gradients vanish and the vectors stay close to their random initialization. `x_max` is now set from the data (90th percentile of the counts, which was 1.5 here). The side effect is that most pairs get full weight, so the frequency weighting does little on a corpus this small.
4. **Scanned-edition front and back matter:** the `.txt` is a 1909 Harvard Classics scan, not a Project Gutenberg file, so there were no `*** START OF` / `*** END OF` markers to cut on (the first check printed `Header found: False`). The file also contained the contents, editor's notes, glossary and index, plus running heads, `HC XI` signature marks and hyphenated line breaks. I located the real start and end in the text itself and cleaned the artefacts with regular expressions.
5. **Hard line wraps and sentence boundaries:** the text breaks lines every ~70 characters, not at sentence ends. Treating each line as a "sentence" would cut contexts in half, so whitespace is collapsed first and `sent_tokenize` is used.
6. **Reproducibility:** Word2Vec results varied between runs until `seed=42` and `workers=1` were set, because multithreaded training is non-deterministic.
7. **Default epochs and `min_count`:** gensim's default of 5 epochs is low for a single book, so 20 were used. `min_count=5` removes words too rare to embed reliably (about 2,800-2,900 words remain).
8. **NLTK resources:** newer NLTK needs `punkt_tab` as well as `punkt`, otherwise `word_tokenize` / `sent_tokenize` raise a `LookupError`.
9. **Preprocessing choice:** removing stopwords shrinks the vocabulary and removes noise, but it also changes the context windows, since words that were three apart may now be adjacent.
10. **Corpus limitations:** the book is 19th-century prose by a single author, so the vectors reflect Darwin's vocabulary rather than modern English. At about 100k tokens it is small by embedding standards. Neighbours of frequent words look sensible (for example "selection" gives "natural", "fittest", "survival"), while rarer words are noisier.

## Repository Contents

- `notebooks/EmbeddingClusteringVectorizationWorkshop.ipynb`: the lab notebook
- `data/origin_of_species.txt`: the book text (public domain)
- `requirements.txt`: Python dependencies (`nltk`, `gensim`, `numpy`, plus `jupyter` and `ipykernel`)
- `README.md`: this file

## AI Disclosure

AI assistance (Claude, by Anthropic) was used in this assignment. It was used to review the notebook against the lab requirements, suggest corpus choices, code and parameter fixes, draft markdown explanations and talking points, and write this README. I reviewed and ran the code and am responsible for the submitted work.
