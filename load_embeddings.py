"""Load static vectors by model directory; raw U is preserved unless cosine=True."""
from pathlib import Path
import numpy as np

def load(folder, filename='embeddings.npy', cosine=False):
    folder = Path(folder)
    W = np.load(folder / filename, allow_pickle=False)
    words = (folder / 'vocab.txt').read_text(encoding='utf-8').splitlines()
    if W.ndim != 2 or W.shape[0] != len(words) or len(set(words)) != len(words):
        raise ValueError('Vocabulary/array alignment check failed')
    if cosine:
        W = W.astype(np.float32, copy=True)
        n = np.linalg.norm(W, axis=1)
        W /= np.maximum(n[:, None], 1e-12)
    return words, W

def nearest(word, words, W, k=10):
    """Cosine neighbors; W may be raw or normalized."""
    idx = {w:i for i,w in enumerate(words)}
    if word not in idx:
        return []
    q = idx[word]
    n = np.linalg.norm(W, axis=1)
    if n[q] == 0:
        return []
    scores = (W @ W[q]) / np.maximum(n*n[q], 1e-12)
    scores[n == 0] = -np.inf
    scores[q] = -np.inf
    return [(words[i], float(scores[i])) for i in np.argsort(-scores)[:k] if np.isfinite(scores[i])]
