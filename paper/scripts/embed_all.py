"""Embed every phrase and test sentence once, with both encoders.

Run from the project root:  .venv/bin/python paper/scripts/embed_all.py
Writes results/embeddings_{qwen,use}.pkl as {text: vector}.
"""
import os
import pickle

import numpy as np

from common import ROOT, TEST_SETS, all_texts

# Keep the TF Hub download inside the project: the default cache is in the
# system temp directory, which the OS clears.
os.environ.setdefault('TFHUB_CACHE_DIR', str(ROOT / '.cache' / 'tfhub'))


def load(model):
    """Return a function mapping a list of texts to an array of embeddings."""
    if model == 'qwen':
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="mps")
        return lambda texts: np.asarray(m.encode_document(list(texts)))
    import tensorflow_hub as hub
    m = hub.load("https://tfhub.dev/google/universal-sentence-encoder/4")
    return lambda texts: m(list(texts)).numpy()


if __name__ == '__main__':
    for model in ('qwen', 'use'):
        encode = load(model)
        emb = {}
        # Qwen embeddings change slightly (up to about 6e-3 per component) with
        # the other texts in the batch. To reproduce the main notebook exactly we
        # call the encoder the way it does: each test set as one list, and each
        # phrase on its own.
        # Five sentences occur in both test sets, so each set's matrix is also
        # stored whole under the key ('test set', name).
        for name, (sentences, _) in TEST_SETS.items():
            X = encode(sentences).astype(np.float64)
            emb[('test set', name)] = X
            emb.update(zip(sentences, X))
        for text in all_texts():
            if text not in emb:
                emb[text] = encode([text])[0].astype(np.float64)
        with open(ROOT / 'results' / f'embeddings_{model}.pkl', 'wb') as f:
            pickle.dump(emb, f)
        print(model, len(emb), 'entries')
