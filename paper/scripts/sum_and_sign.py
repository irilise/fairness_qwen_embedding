"""What does the subtraction in a contrast vector contribute? Difference vs sum vs
single pole (part A), and order of subtraction / leave-one-out / classifier
invariance (part B).

Reads only the precomputed embeddings via common.py; no model is loaded.
Run from the project root:  .venv/bin/python paper/scripts/sum_and_sign.py
Output: results/sum_and_sign.pkl, a dict of tidy pandas DataFrames (nothing rounded).
Every DataFrame has `model` ('use' / 'qwen'); per-test-set ones also `test_set`
('Short (36)' / 'Long (200)'). Fair = 1 is the positive class everywhere.
Common metric columns:
  auc        ROC AUC of the score, fair positive (< 0.5 = ranking reversed)
  acc0       accuracy of predicting fair when score > 0
  share_pos  share of sentences with score > 0
  acc_med    accuracy when predicting fair for score > median score of the test set
  f1         F1 of the score > 0 rule, fair positive

Keys
----
'sanity'           model, test_set, acc0 of S-FairVec, expected, match (bool).
'partA'            model, test_set, concept (the 7 evaluative concepts plus
                   'Combination (5 dims)'), pairs ('pair 0' / 'mean of 10'),
                   reference ('difference' a-b, 'sum' a+b, 'positive pole' a,
                   'negative pole' b), auc, acc0, share_pos, acc_med, cos_ab.
                   For a concept, a / b are the pole embeddings of pair 0 or the
                   mean over the 10 pairs of the positive / negative embeddings.
                   For the combination, a = sum over the five dimensions of that
                   dimension's a (so 'difference' with pair 0 is S-FairVec).
                   cos_ab = cosine(a, b) of those vectors.
'partA_cos_diff_sum'  model, concept, pairs, cos_diff_sum = cosine(a-b, a+b).
'norms'            model, dimension, norm of the pair-0 difference vector.
'cosine_matrix'    model, dim_i, dim_j, cosine between pair-0 dimension vectors
                   (long form of the 5x5 matrix).
'sign_patterns'    model, test_set, pattern (tuple of +1/-1 in DIMENSIONS order),
                   reversed (comma-joined names of the dimensions with -1, or
                   'none'), n_reversed, canonical (n_reversed <= 2), acc0, f1, auc.
'leave_one_out'    model, test_set, variant ('original', 'without <dim>',
                   'only <dim>', 'reversed <dim>'), kind ('original' /
                   'leave-one-out' / 'single' / 'single reversal'), dimension
                   (None for original), acc0, f1, auc, acc_med, share_pos.
'equal_weight'     model, test_set, variant ('equal-weight' or 'equal-weight,
                   reversed <dim>'), dimension, acc0, f1, auc, acc_med, share_pos.
                   Each pair-0 dimension vector is unit-normalised before summing.
'contribution'     model, test_set (Long only), dimension, cov_share =
                   cov(s_d, S)/var(S) (shares sum to 1), corr = corr(s_d, S),
                   var_d = var(s_d), where s_d = X @ v_d and S = sum_d s_d.
'classifier'       model, scaler (bool), n_train, n_test, test_acc, expected_acc
                   (only for scaler=False; NaN otherwise).
'classifier_flip'  model, scaler, flipped ('<dim>' or 'all five'),
                   n_pred_changed (held-out predictions that differ from the
                   unflipped fit), max_abs_dprob (max |delta P(fair)| on the
                   held-out set), test_acc.
"""
import itertools
import pickle

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import (DIMENSIONS, EVALUATIVE, MODELS, PAIRS, ROOT, TEST_SETS,
                    load_embeddings, sentence_matrix, sfairvec)

EXPECTED_SANITY = {('use', 'Short (36)'): 0.889, ('use', 'Long (200)'): 0.800,
                   ('qwen', 'Short (36)'): 0.972, ('qwen', 'Long (200)'): 0.920}
EXPECTED_CLF = {'use': 0.862, 'qwen': 0.828}
CLF_ORDER = ('Public benefit', 'Consequence', 'Personal benefit', 'Emotion', 'Responsibility')
LONG = 'Long (200)'


def cos(u, v):
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))


def metrics(score, y):
    pred0 = (score > 0).astype(int)
    med = np.median(score)
    return dict(auc=roc_auc_score(y, score),
                acc0=float((pred0 == y).mean()),
                share_pos=float(pred0.mean()),
                acc_med=float(((score > med).astype(int) == y).mean()),
                f1=f1_score(y, pred0, zero_division=0))


def poles(emb, concept, which):
    """(a, b) for pair 0 or for the mean over the concept's pairs."""
    pairs = PAIRS[concept][:1] if which == 'pair 0' else PAIRS[concept]
    a = np.mean([emb[p[0]] for p in pairs], axis=0)
    b = np.mean([emb[p[1]] for p in pairs], axis=0)
    return a, b


def part_a(model, emb, data):
    rows, cos_rows = [], []
    for which in ('pair 0', 'mean of 10'):
        ab = {c: poles(emb, c, which) for c in EVALUATIVE}
        ab['Combination (5 dims)'] = (sum(ab[d][0] for d in DIMENSIONS),
                                      sum(ab[d][1] for d in DIMENSIONS))
        for concept, (a, b) in ab.items():
            refs = {'difference': a - b, 'sum': a + b, 'positive pole': a, 'negative pole': b}
            cos_rows.append(dict(model=model, concept=concept, pairs=which,
                                 cos_diff_sum=cos(a - b, a + b)))
            for ts, (X, y) in data.items():
                for ref, v in refs.items():
                    rows.append(dict(model=model, test_set=ts, concept=concept, pairs=which,
                                     reference=ref, cos_ab=cos(a, b), **metrics(X @ v, y)))
    return rows, cos_rows


def classifier(model, emb, X, y):
    vecs = {d: emb[PAIRS[d][0][0]] - emb[PAIRS[d][0][1]] for d in DIMENSIONS}
    F = np.column_stack([X @ vecs[d] for d in CLF_ORDER])
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=1 / 7.0, random_state=0)
    clf_rows, flip_rows = [], []
    for scaler in (False, True):
        def fit(Fm):
            steps = ([StandardScaler()] if scaler else []) + [PCA(.95), LogisticRegression(solver='lbfgs')]
            p = make_pipeline(*steps).fit(Fm[tr], y[tr])
            return p.predict(Fm[te]), p.predict_proba(Fm[te])[:, 1]
        pred, prob = fit(F)
        clf_rows.append(dict(model=model, scaler=scaler, n_train=len(tr), n_test=len(te),
                             test_acc=float((pred == y[te]).mean()),
                             expected_acc=EXPECTED_CLF[model] if not scaler else np.nan))
        flips = [(d, [i]) for i, d in enumerate(CLF_ORDER)] + [('all five', list(range(5)))]
        for name, cols in flips:
            Ff = F.copy()
            Ff[:, cols] *= -1
            pf, qf = fit(Ff)
            flip_rows.append(dict(model=model, scaler=scaler, flipped=name,
                                  n_pred_changed=int((pf != pred).sum()),
                                  max_abs_dprob=float(np.abs(qf - prob).max()),
                                  test_acc=float((pf == y[te]).mean())))
    return clf_rows, flip_rows


def main():
    out = {k: [] for k in ('sanity', 'partA', 'partA_cos_diff_sum', 'norms', 'cosine_matrix',
                           'sign_patterns', 'leave_one_out', 'equal_weight', 'contribution',
                           'classifier', 'classifier_flip')}
    for model in MODELS:
        emb = load_embeddings(model)
        data = {ts: sentence_matrix(emb, ts) for ts in TEST_SETS}

        # sanity check
        for ts, (X, y) in data.items():
            acc = float(((X @ sfairvec(emb) > 0).astype(int) == y).mean())
            exp = EXPECTED_SANITY[(model, ts)]
            out['sanity'].append(dict(model=model, test_set=ts, acc0=acc, expected=exp,
                                      match=abs(acc - exp) < 5e-4))
            assert abs(acc - exp) < 5e-4, (model, ts, acc, exp)

        # part A
        r, c = part_a(model, emb, data)
        out['partA'] += r
        out['partA_cos_diff_sum'] += c

        # part B
        V = {d: emb[PAIRS[d][0][0]] - emb[PAIRS[d][0][1]] for d in DIMENSIONS}
        for d in DIMENSIONS:
            out['norms'].append(dict(model=model, dimension=d, norm=float(np.linalg.norm(V[d]))))
            for d2 in DIMENSIONS:
                out['cosine_matrix'].append(dict(model=model, dim_i=d, dim_j=d2, cosine=cos(V[d], V[d2])))

        for ts, (X, y) in data.items():
            S = {d: X @ V[d] for d in DIMENSIONS}
            for signs in itertools.product((1, -1), repeat=5):
                rev = [d for d, s in zip(DIMENSIONS, signs) if s < 0]
                m = metrics(sum(s * S[d] for d, s in zip(DIMENSIONS, signs)), y)
                out['sign_patterns'].append(dict(
                    model=model, test_set=ts, pattern=signs, reversed=', '.join(rev) or 'none',
                    n_reversed=len(rev), canonical=len(rev) <= 2,
                    acc0=m['acc0'], f1=m['f1'], auc=m['auc']))

            total = sum(S.values())
            out['leave_one_out'].append(dict(model=model, test_set=ts, variant='original',
                                             kind='original', dimension=None, **metrics(total, y)))
            for d in DIMENSIONS:
                for variant, kind, sc in ((f'without {d}', 'leave-one-out', total - S[d]),
                                          (f'only {d}', 'single', S[d]),
                                          (f'reversed {d}', 'single reversal', total - 2 * S[d])):
                    out['leave_one_out'].append(dict(model=model, test_set=ts, variant=variant,
                                                     kind=kind, dimension=d, **metrics(sc, y)))

            U = {d: X @ (V[d] / np.linalg.norm(V[d])) for d in DIMENSIONS}
            tu = sum(U.values())
            out['equal_weight'].append(dict(model=model, test_set=ts, variant='equal-weight',
                                            dimension=None, **metrics(tu, y)))
            for d in DIMENSIONS:
                out['equal_weight'].append(dict(model=model, test_set=ts,
                                                variant=f'equal-weight, reversed {d}', dimension=d,
                                                **metrics(tu - 2 * U[d], y)))

            if ts == LONG:
                var_t = np.var(total, ddof=1)
                for d in DIMENSIONS:
                    out['contribution'].append(dict(
                        model=model, test_set=ts, dimension=d,
                        cov_share=float(np.cov(S[d], total, ddof=1)[0, 1] / var_t),
                        corr=float(np.corrcoef(S[d], total)[0, 1]),
                        var_d=float(np.var(S[d], ddof=1))))

        X, y = data[LONG]
        cr, fr = classifier(model, emb, X, y)
        out['classifier'] += cr
        out['classifier_flip'] += fr

    res = {k: pd.DataFrame(v) for k, v in out.items()}
    path = ROOT / 'results' / 'sum_and_sign.pkl'
    with open(path, 'wb') as f:
        pickle.dump(res, f)
    print('saved', path, {k: len(v) for k, v in res.items()})


if __name__ == '__main__':
    main()
