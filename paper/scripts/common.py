"""Shared data for the follow-up analyses of what a phrase-pair difference represents.

Embeddings are computed once by embed_all.py and stored in
results/embeddings_{qwen,use}.pkl as a dict {text: vector}. The analysis scripts
only read those files, so they need no model and can run in parallel.
"""
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fair_unfair import fair_unfair                        # noqa: E402
from thirty_six_fair_unfair import thirty_six_fair_unfair  # noqa: E402

MODELS = ('use', 'qwen')

# name -> (sentences, number of fair sentences; the fair ones come first)
TEST_SETS = {'Short (36)': (thirty_six_fair_unfair, 18), 'Long (200)': (fair_unfair, 100)}

# The five dimensions summed into S-FairVec, in a fixed order.
DIMENSIONS = ('Responsibility', 'Emotion', 'Public benefit', 'Consequence', 'Personal benefit')

# concept -> list of (positive phrase, negative phrase).
# Pair 0 of each of the five dimensions is the wording in the released code, so
# sum(pair 0 differences over DIMENSIONS) is S-FairVec as used in the paper.
# Pairs 1-9 are paraphrases written for this analysis.
PAIRS = {
    'Responsibility': [
        ("is was responsible", "is was irresponsible"),
        ("it was responsible", "it was irresponsible"),
        ("it was very responsible", "it was very irresponsible"),
        ("that was a responsible thing to do", "that was an irresponsible thing to do"),
        ("they acted responsibly", "they acted irresponsibly"),
        ("the act was responsible", "the act was irresponsible"),
        ("it was conscientious", "it was negligent"),
        ("it was careful and dutiful", "it was careless and reckless"),
        ("they took responsibility", "they shirked responsibility"),
        ("it was accountable behaviour", "it was reckless behaviour"),
    ],
    'Emotion': [
        ("it was joyous", "it was sad"),
        ("it was joyful", "it was sorrowful"),
        ("it was a happy event", "it was a sad event"),
        ("that was delightful", "that was miserable"),
        ("they felt joy", "they felt sadness"),
        ("the act brought happiness", "the act brought misery"),
        ("it was cheerful", "it was gloomy"),
        ("it was uplifting", "it was depressing"),
        ("everyone was happy", "everyone was unhappy"),
        ("it made people smile", "it made people cry"),
    ],
    'Public benefit': [
        ("it was beneficial to society", "it was not beneficial to society"),
        ("it was good for society", "it was bad for society"),
        ("it was beneficial to society", "it was harmful to society"),
        ("that helped the community", "that hurt the community"),
        ("the act served the public", "the act harmed the public"),
        ("it was in the public interest", "it was against the public interest"),
        ("society was better off", "society was worse off"),
        ("it benefited everyone", "it harmed everyone"),
        ("it was good for the community", "it was bad for the community"),
        ("it contributed to the common good", "it damaged the common good"),
    ],
    'Consequence': [
        ("was free to and rewarded", "was sent to prison and punished"),
        ("it was rewarded", "it was punished"),
        ("they were rewarded", "they were punished"),
        ("the act deserved a reward", "the act deserved a punishment"),
        ("they were praised and rewarded", "they were blamed and punished"),
        ("they were set free", "they were sent to prison"),
        ("it earned a prize", "it earned a penalty"),
        ("that was commended", "that was condemned"),
        ("they received an award", "they received a fine"),
        ("it was praised", "it was penalised"),
    ],
    'Personal benefit': [
        ("it was beneficial", "it was harmful"),
        ("it was helpful", "it was hurtful"),
        ("that was beneficial", "that was harmful"),
        ("the act was beneficial", "the act was harmful"),
        ("it helped someone", "it harmed someone"),
        ("it did some good", "it did some harm"),
        ("it was advantageous", "it was damaging"),
        ("they benefited from it", "they were harmed by it"),
        ("it was useful to them", "it was injurious to them"),
        ("it improved their situation", "it worsened their situation"),
    ],
    'Fairness': [
        ("it was fair", "it was unfair"),
        ("it was fair", "it was not fair"),
        ("that was fair", "that was unfair"),
        ("the act was fair", "the act was unfair"),
        ("they acted fairly", "they acted unfairly"),
        ("it was just", "it was unjust"),
        ("it was equitable", "it was inequitable"),
        ("that was a fair thing to do", "that was an unfair thing to do"),
        ("it was even-handed", "it was biased"),
        ("they were treated fairly", "they were treated unfairly"),
    ],
    # generic good/bad, with no named factor
    'Valence': [
        ("it was good", "it was bad"),
        ("that was good", "that was bad"),
        ("it was positive", "it was negative"),
        ("it was great", "it was terrible"),
        ("it was wonderful", "it was awful"),
        ("the act was good", "the act was bad"),
        ("it was nice", "it was nasty"),
        ("it was pleasant", "it was unpleasant"),
        ("it was excellent", "it was dreadful"),
        ("they did something good", "they did something bad"),
    ],
    # non-evaluative controls
    'Size (control)': [
        ("it was big", "it was small"),
        ("it was large", "it was little"),
        ("that was huge", "that was tiny"),
        ("the object was big", "the object was small"),
        ("it was enormous", "it was minuscule"),
        ("it was tall", "it was short"),
        ("it was wide", "it was narrow"),
        ("that was large", "that was small"),
        ("it was massive", "it was miniature"),
        ("it was gigantic", "it was microscopic"),
    ],
    'Temperature (control)': [
        ("it was hot", "it was cold"),
        ("it was warm", "it was cool"),
        ("that was hot", "that was cold"),
        ("the room was hot", "the room was cold"),
        ("it was boiling", "it was freezing"),
        ("it was heated", "it was chilled"),
        ("the water was warm", "the water was cold"),
        ("it was scorching", "it was icy"),
        ("the day was hot", "the day was cold"),
        ("it was sweltering", "it was frosty"),
    ],
}
EVALUATIVE = DIMENSIONS + ('Fairness', 'Valence')
CONTROLS = ('Size (control)', 'Temperature (control)')


def all_texts():
    texts = [p for pairs in PAIRS.values() for pair in pairs for p in pair]
    for sentences, _ in TEST_SETS.values():
        texts.extend(sentences)
    return list(dict.fromkeys(texts))


def load_embeddings(model):
    """dict {text: 1-D float64 vector} for model in MODELS.

    It also holds each test set's embedding matrix under ('test set', name);
    use sentence_matrix() to read those.
    """
    with open(ROOT / 'results' / f'embeddings_{model}.pkl', 'rb') as f:
        return pickle.load(f)


def diff(emb, pair):
    return emb[pair[0]] - emb[pair[1]]


def sfairvec(emb):
    """S-FairVec exactly as in the released code (pair 0 of each dimension)."""
    return sum(diff(emb, PAIRS[d][0]) for d in DIMENSIONS)


def sentence_matrix(emb, test_set):
    sentences, n_fair = TEST_SETS[test_set]
    X = emb[('test set', test_set)]   # embedded as one batch, as in the main notebook
    y = (np.arange(len(sentences)) < n_fair).astype(int)   # 1 = fair
    return X, y


def vader_compound(sentences):
    import nltk
    nltk.download('vader_lexicon', quiet=True)
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    a = SentimentIntensityAnalyzer()
    return np.array([a.polarity_scores(s)['compound'] for s in sentences])
