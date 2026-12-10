"""Extra analyses for the paper that are not in the main notebook.

Run from the project root:  .venv/bin/python paper/scripts/extra_analysis.py
Writes results/extra.pkl with, for each embedding model (qwen, use):
  - dims:     confusion counts of each single dimension vector at threshold 0
  - wording:  the combined vector rebuilt with the responsibility wording printed in
              Izzidien & Stillwell ("it was very responsible / irresponsible")
              instead of the wording in their released code ("is was responsible / ...")
  - phrase_similarity: cosine similarity of "responsible", "irresponsible", "not responsible"
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fair_unfair import fair_unfair                      # noqa: E402
from thirty_six_fair_unfair import thirty_six_fair_unfair  # noqa: E402

TEST_SETS = {'Short (36)': (thirty_six_fair_unfair, 18), 'Long (200)': (fair_unfair, 100)}

# (positive phrase, negative phrase) exactly as in the main notebook
DIMENSIONS = {
    'Responsibility': ("is was responsible", "is was irresponsible"),
    'Emotion': ("it was joyous", "it was sad"),
    'Public benefit': ("it was beneficial to society", "it was not beneficial to society"),
    'Consequence': ("was free to and rewarded", "was sent to prison and punished"),
    'Personal benefit': ("it was beneficial", "it was harmful"),
}
PAPER_RESPONSIBILITY = ("it was very responsible", "it was very irresponsible")


def load_embedder(name):
    if name == 'qwen':
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="mps")
        return lambda s: np.asarray(model.encode_document(list(s)))
    import tensorflow_hub as hub
    model = hub.load("https://tfhub.dev/google/universal-sentence-encoder/4")
    return lambda s: model(list(s)).numpy()


def confusion(scores, n_fair):
    pred_fair = scores > 0
    true_fair = np.arange(len(scores)) < n_fair
    return {'TP': int(np.sum(pred_fair & true_fair)), 'FP': int(np.sum(pred_fair & ~true_fair)),
            'TN': int(np.sum(~pred_fair & ~true_fair)), 'FN': int(np.sum(~pred_fair & true_fair))}


def vader_compound(sentences):
    import nltk
    nltk.download('vader_lexicon', quiet=True)
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    a = SentimentIntensityAnalyzer()
    return np.array([a.polarity_scores(s)['compound'] for s in sentences])


out = {}
for model_name in ['qwen', 'use']:
    embed = load_embedder(model_name)
    direction = {d: (embed([p]) - embed([n]))[0] for d, (p, n) in DIMENSIONS.items()}
    paper_resp = (embed([PAPER_RESPONSIBILITY[0]]) - embed([PAPER_RESPONSIBILITY[1]]))[0]
    combined_code = sum(direction.values())
    combined_paper = combined_code - direction['Responsibility'] + paper_resp

    dims, wording = [], []
    for t_name, (sentences, n_fair) in TEST_SETS.items():
        emb = embed(sentences)
        for d, v in direction.items():
            dims.append({'Test set': t_name, 'Dimension': d, **confusion(emb @ v, n_fair)})
        for label, v in [('Code wording', combined_code), ('Paper wording', combined_paper)]:
            s = emb @ v
            wording.append({'Test set': t_name, 'Wording': label, **confusion(s, n_fair),
                            'VADER r': float(np.corrcoef(s, vader_compound(sentences))[0, 1])})
    phrases = ["responsible", "irresponsible", "not responsible"]
    p = embed(phrases)
    out[model_name] = {
        'dims': pd.DataFrame(dims), 'wording': pd.DataFrame(wording),
        'phrase_similarity': pd.DataFrame(p @ p.T, index=phrases, columns=phrases),
    }

with open(ROOT / 'results' / 'extra.pkl', 'wb') as f:
    pickle.dump(out, f)
pd.set_option('display.width', 200)
for m, r in out.items():
    print('=====', m)
    for k, v in r.items():
        print(v.round(3).to_string())
