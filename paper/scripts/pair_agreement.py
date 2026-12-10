"""Many phrase pairs per concept: do the pair differences agree on a direction?

Run from the project root:  .venv/bin/python paper/scripts/pair_agreement.py
Reads the precomputed embeddings (common.load_embeddings); loads no model.
Writes results/pair_agreement.pkl, a dict with the keys below. Nothing is rounded.
All DataFrames are long format with a `model` column ('use' or 'qwen') and, for
classification results, a `test_set` column ('Short (36)' or 'Long (200)').

Definitions
-----------
* difference vector: emb(positive phrase) - emb(negative phrase) for each of the
  90 pairs in common.PAIRS (9 concepts x 10 pairs). "Unit difference" = that
  vector divided by its L2 norm.
* template rule 'first2' (main rule): the first two whitespace-separated words of
  the POSITIVE phrase, lower-cased (e.g. "it was", "that was", "the act",
  "they acted", "they were"). Rule 'first1' (coarser sensitivity check): the first
  word only (it / that / the / they / ...).
* For two pairs i != j, template relation is
    'same'      if their templates are equal OR they share an identical phrase
                (positive or negative), e.g. Public benefit pairs 0 and 2;
    'different' otherwise;
    'any'       = no restriction.
* "other evaluative" = the concepts in common.EVALUATIVE other than the concept
  itself (for a control concept: all 7 evaluative concepts). "controls" = the
  concepts in common.CONTROLS other than the concept itself.

Keys
----
sanity : DataFrame [model, test_set, accuracy, expected]
    accuracy of (X @ sfairvec) > 0, checked against the expected values.
pairs : DataFrame [idx, concept, pair, positive, negative, template_first2,
                   template_first1, evaluative]
    the 90 difference vectors in matrix order (idx = row of the cosine matrix).
cosine_matrices : dict model -> {'matrix': (90, 90) ndarray, 'labels': list of
    (concept, pair) tuples}. Cosine between unit difference vectors.
between_concept : DataFrame [model, concept_a, concept_b, mean_cos, n]
    9 x 9 mean cosine between pairs of concept_a and pairs of concept_b; the
    diagonal (concept_a == concept_b) is the within-concept mean over off-diagonal
    pair-pairs (i != j) only. n = number of pair-pairs averaged.
within_between : DataFrame [model, concept, template_rule, relation, comparison,
                            mean_cos, n]
    comparison in {'within', 'other_evaluative', 'controls'}; relation in
    {'any', 'different', 'same'}; template_rule = 'none' for relation 'any',
    else 'first2' / 'first1'. concept also takes the pooled value
    'ALL evaluative' (all pair-pairs whose first member is in an evaluative
    concept, pooled, not a mean of concept means). Each pair-pair of distinct
    vectors is counted once per direction (i, j) and (j, i) - means unaffected.
within_minus_between : DataFrame [model, concept, template_rule, relation,
    within, other_evaluative, controls, within_minus_other_evaluative,
    within_minus_controls, n_within]
    wide summary of within_between for the same (concept, rule, relation).
    relation 'different' compares different-template pairs within the concept
    with different-template pairs across concepts. Rows with relation
    'within_diff_vs_between_same' compare within-concept different-template
    (within) with cross-concept SAME-template (other_evaluative / controls).
nn : DataFrame [model, variant, concept, accuracy, chance_mean, p_value, n,
                n_perm]
    1-nearest-neighbour concept accuracy (cosine, neighbour != self). variant
    'all' uses every other vector as a candidate; variant 'exclude_same_template'
    (rule first2) only allows candidates with a different template relation from
    the query. concept 'ALL' = overall. Null: concept labels permuted over the 90
    vectors (n_perm permutations, seed 0), neighbours kept fixed; chance_mean =
    mean permuted accuracy; p_value = (1 + #(perm >= observed)) / (1 + n_perm).
nn_template : DataFrame [model, template_rule, accuracy, chance_mean, p_value,
                         n_perm]
    fraction of vectors whose nearest neighbour (variant 'all') has an equal
    template string under the rule (shared identical phrases not added here),
    with a null that permutes the template labels over the 90 vectors.
svd_share : DataFrame [model, vector_set, k, share]
    share of the total uncentred squared norm of the unit difference vectors
    captured by the first k right singular directions (k = 1, 2, 3, 5; also 10
    for the larger sets). vector_set 'evaluative (70)' is the requested one;
    'all (90)' and 'controls (20)' are given for reference.
concept_means : DataFrame [model, concept, norm, cos_valence, cos_fairness,
                           abs_cos_sv1_evaluative]
    concept mean direction = mean of the concept's 10 RAW differences. cos with
    the Valence and Fairness mean directions; abs cosine with the first singular
    direction of the 70 evaluative unit differences (sign of an SVD is arbitrary).
concept_mean_cosine : DataFrame [model, concept_a, concept_b, cos]
    9 x 9 cosine between concept mean directions (long format).
concept_mean_cosine_matrices : dict model -> {'matrix': (9, 9) ndarray,
                                              'labels': list of concept names}
classification_pairs : DataFrame [model, test_set, concept, pair, accuracy, f1,
                                  auc]
    scores = X @ v for v = a single raw difference vector (pair 0..9) or the mean
    of the 10 raw differences (pair = 'mean10'). accuracy: (score > 0) == fair;
    f1: fair is the positive class, prediction score > 0; auc: ROC AUC of score
    with fair = 1. pair is stored as a string ('0'..'9', 'mean10').
classification_summary : DataFrame [model, test_set, concept, metric, pair0,
    single_min, single_median, single_max, single_sd, mean10]
    single_* over the 10 individual pairs; single_sd is the sample SD (ddof=1).
sfairvec_random : DataFrame [model, test_set, variant_id, choice, accuracy, f1,
                             auc]
    200 random S-FairVec variants: one random pair index (0..9, uniform, may be
    0) per dimension, chosen with numpy default_rng(1); the same 200 choices
    are used for both models and both test sets. choice is a tuple of 5 pair
    indices in DIMENSIONS order.
sfairvec_summary : DataFrame [model, test_set, metric, original, sfairvec10,
                              random_min, random_median, random_max, random_sd]
    original = sum of pair-0 differences (common.sfairvec); sfairvec10 = sum
    over the five dimensions of the mean-of-10 raw difference.
settings : dict of the constants used (seeds, n_perm, n_random, rules).
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CONTROLS, DIMENSIONS, EVALUATIVE, MODELS, PAIRS, ROOT,  # noqa: E402
                    TEST_SETS, diff, load_embeddings, sentence_matrix, sfairvec)

N_PERM = 10000
PERM_SEED = 0
N_RANDOM = 200
RANDOM_SEED = 1
EXPECTED = {('use', 'Short (36)'): 0.889, ('use', 'Long (200)'): 0.800,
            ('qwen', 'Short (36)'): 0.972, ('qwen', 'Long (200)'): 0.920}
CONCEPTS = list(PAIRS)
RULES = {'first2': 2, 'first1': 1}


# ----------------------------------------------------------------- bookkeeping
def pair_table():
    rows = []
    for c in CONCEPTS:
        for k, (pos, neg) in enumerate(PAIRS[c]):
            w = pos.lower().split()
            rows.append(dict(idx=len(rows), concept=c, pair=k, positive=pos, negative=neg,
                             template_first2=' '.join(w[:2]), template_first1=w[0],
                             evaluative=c in EVALUATIVE))
    return pd.DataFrame(rows)


def same_template_matrix(pairs, rule):
    t = pairs[f'template_{rule}'].to_numpy()
    same = t[:, None] == t[None, :]
    phrases = [set(p) for p in zip(pairs.positive, pairs.negative)]
    shared = np.array([[bool(a & b) for b in phrases] for a in phrases])
    return same | shared


# ----------------------------------------------------------------- part 1
def cosine_matrix(emb, pairs):
    D = np.stack([diff(emb, (p, n)) for p, n in zip(pairs.positive, pairs.negative)])
    U = D / np.linalg.norm(D, axis=1, keepdims=True)
    return D, U, U @ U.T


def between_concept(model, C, conc):
    rows = []
    off = ~np.eye(len(conc), dtype=bool)
    for a in CONCEPTS:
        for b in CONCEPTS:
            m = (conc[:, None] == a) & (conc[None, :] == b) & off
            rows.append(dict(model=model, concept_a=a, concept_b=b,
                             mean_cos=C[m].mean(), n=int(m.sum())))
    return rows


def within_between(model, C, conc, same_by_rule):
    off = ~np.eye(len(conc), dtype=bool)
    is_eval = np.isin(conc, EVALUATIVE)
    is_ctrl = np.isin(conc, CONTROLS)
    rows = []
    relations = [('none', 'any', np.ones_like(off))]
    for rule, same in same_by_rule.items():
        relations += [(rule, 'different', ~same), (rule, 'same', same)]
    for c in CONCEPTS + ['ALL evaluative']:
        row_sel = is_eval if c == 'ALL evaluative' else conc == c
        for rule, rel, rel_m in relations:
            if c == 'ALL evaluative':
                same_concept = conc[:, None] == conc[None, :]
                cols = {'within': same_concept,
                        'other_evaluative': ~same_concept & is_eval[None, :],
                        'controls': np.broadcast_to(is_ctrl[None, :], off.shape)}
            else:
                cols = {'within': np.broadcast_to((conc == c)[None, :], off.shape),
                        'other_evaluative': np.broadcast_to((is_eval & (conc != c))[None, :],
                                                            off.shape),
                        'controls': np.broadcast_to((is_ctrl & (conc != c))[None, :],
                                                    off.shape)}
            for comp, col_m in cols.items():
                m = row_sel[:, None] & col_m & rel_m & off
                rows.append(dict(model=model, concept=c, template_rule=rule, relation=rel,
                                 comparison=comp,
                                 mean_cos=C[m].mean() if m.any() else np.nan,
                                 n=int(m.sum())))
    return rows


def within_minus_between(wb):
    out = []
    key = ['model', 'concept', 'template_rule', 'relation']
    for (model, c, rule, rel), g in wb.groupby(key, sort=False):
        v = g.set_index('comparison')
        out.append(dict(model=model, concept=c, template_rule=rule, relation=rel,
                        within=v.mean_cos['within'],
                        other_evaluative=v.mean_cos['other_evaluative'],
                        controls=v.mean_cos['controls'], n_within=int(v.n['within'])))
    # within-concept different template vs cross-concept same template
    for (model, c, rule), g in wb[wb.relation != 'any'].groupby(
            ['model', 'concept', 'template_rule'], sort=False):
        w = g[(g.relation == 'different') & (g.comparison == 'within')].iloc[0]
        s = g[g.relation == 'same'].set_index('comparison')
        out.append(dict(model=model, concept=c, template_rule=rule,
                        relation='within_diff_vs_between_same', within=w.mean_cos,
                        other_evaluative=s.mean_cos['other_evaluative'],
                        controls=s.mean_cos['controls'], n_within=int(w.n)))
    df = pd.DataFrame(out)
    df['within_minus_other_evaluative'] = df.within - df.other_evaluative
    df['within_minus_controls'] = df.within - df.controls
    return df


def nearest(C, allowed):
    S = np.where(allowed, C, -np.inf)
    return S.argmax(axis=1)


def perm_test(labels, nn, rng, groups=None):
    """Accuracy of labels[i] == labels[nn[i]], overall and per group (by the label
    itself unless groups is given), against a label-permutation null."""
    def acc(lab):
        hit = lab == lab[nn]
        res = {'ALL': hit.mean()}
        if groups is None:
            for c in CONCEPTS:
                res[c] = hit[lab == c].mean()
        return res
    obs = acc(labels)
    null = {k: np.empty(N_PERM) for k in obs}
    for p in range(N_PERM):
        r = acc(rng.permutation(labels))
        for k in obs:
            null[k][p] = r[k]
    return {k: (obs[k], null[k].mean(), (1 + (null[k] >= obs[k] - 1e-12).sum()) / (1 + N_PERM))
            for k in obs}


def nn_analysis(model, C, conc, same_first2, templates):
    n = len(conc)
    off = ~np.eye(n, dtype=bool)
    rows = []
    rng = np.random.default_rng(PERM_SEED)
    for variant, allowed in [('all', off), ('exclude_same_template', off & ~same_first2)]:
        nn = nearest(C, allowed)
        for k, (a, ch, p) in perm_test(conc, nn, rng).items():
            rows.append(dict(model=model, variant=variant, concept=k, accuracy=a,
                             chance_mean=ch, p_value=p,
                             n=n if k == 'ALL' else int((conc == k).sum()), n_perm=N_PERM))
    nn_all = nearest(C, off)
    trows = []
    for rule, t in templates.items():
        # 'same' relation also counts identical shared phrases; with permuted
        # template labels only template equality can be permuted, so use equality
        a, ch, p = perm_test(t, nn_all, rng, groups=False)['ALL']
        trows.append(dict(model=model, template_rule=rule, accuracy=a, chance_mean=ch,
                          p_value=p, n_perm=N_PERM))
    return rows, trows


# ----------------------------------------------------------------- part 2
def svd_share(model, U, pairs):
    rows = []
    sets = {'evaluative (70)': pairs.evaluative.to_numpy(),
            'all (90)': np.ones(len(pairs), bool),
            'controls (20)': ~pairs.evaluative.to_numpy()}
    for name, sel in sets.items():
        s = np.linalg.svd(U[sel], compute_uv=False)
        cum = np.cumsum(s ** 2) / (s ** 2).sum()
        for k in (1, 2, 3, 5, 10):
            if k <= sel.sum() and not (name == 'controls (20)' and k == 10):
                rows.append(dict(model=model, vector_set=name, k=k, share=cum[k - 1]))
    return rows


def concept_means(model, D, U, pairs):
    conc = pairs.concept.to_numpy()
    M = np.stack([D[conc == c].mean(axis=0) for c in CONCEPTS])
    Mu = M / np.linalg.norm(M, axis=1, keepdims=True)
    CM = Mu @ Mu.T
    sv1 = np.linalg.svd(U[pairs.evaluative.to_numpy()], full_matrices=False)[2][0]
    iv, iff = CONCEPTS.index('Valence'), CONCEPTS.index('Fairness')
    rows = [dict(model=model, concept=c, norm=np.linalg.norm(M[i]), cos_valence=CM[i, iv],
                 cos_fairness=CM[i, iff], abs_cos_sv1_evaluative=abs(Mu[i] @ sv1))
            for i, c in enumerate(CONCEPTS)]
    long = [dict(model=model, concept_a=a, concept_b=b, cos=CM[i, j])
            for i, a in enumerate(CONCEPTS) for j, b in enumerate(CONCEPTS)]
    return rows, long, CM, M


# ----------------------------------------------------------------- part 3
def metrics(X, y, v):
    s = X @ v
    pred = (s > 0).astype(int)
    return dict(accuracy=(pred == y).mean(), f1=f1_score(y, pred, pos_label=1, zero_division=0),
                auc=roc_auc_score(y, s))


def classification(model, emb, D, pairs, choices):
    conc = pairs.concept.to_numpy()
    prow, srow = [], []
    for ts in TEST_SETS:
        X, y = sentence_matrix(emb, ts)
        for c in CONCEPTS:
            Dc = D[conc == c]
            for k in range(len(Dc)):
                prow.append(dict(model=model, test_set=ts, concept=c, pair=str(k),
                                 **metrics(X, y, Dc[k])))
            prow.append(dict(model=model, test_set=ts, concept=c, pair='mean10',
                             **metrics(X, y, Dc.mean(axis=0))))
        dim_D = {d: D[conc == d] for d in DIMENSIONS}
        for vid, ch in enumerate(choices):
            v = sum(dim_D[d][k] for d, k in zip(DIMENSIONS, ch))
            srow.append(dict(model=model, test_set=ts, variant_id=vid, choice=tuple(int(k) for k in ch),
                             **metrics(X, y, v)))
        orig = metrics(X, y, sfairvec(emb))
        ten = metrics(X, y, sum(dim_D[d].mean(axis=0) for d in DIMENSIONS))
        srow.append(dict(model=model, test_set=ts, variant_id='original', choice=(0,) * 5, **orig))
        srow.append(dict(model=model, test_set=ts, variant_id='sfairvec10', choice=None, **ten))
    return prow, srow


def classification_summary(cp):
    out = []
    for (model, ts, c), g in cp.groupby(['model', 'test_set', 'concept'], sort=False):
        single = g[g.pair != 'mean10']
        for m in ('accuracy', 'f1', 'auc'):
            out.append(dict(model=model, test_set=ts, concept=c, metric=m,
                            pair0=g.loc[g.pair == '0', m].item(),
                            single_min=single[m].min(), single_median=single[m].median(),
                            single_max=single[m].max(), single_sd=single[m].std(ddof=1),
                            mean10=g.loc[g.pair == 'mean10', m].item()))
    return pd.DataFrame(out)


def sfairvec_summary(sr):
    out = []
    for (model, ts), g in sr.groupby(['model', 'test_set'], sort=False):
        rnd = g[~g.variant_id.isin(['original', 'sfairvec10'])]
        for m in ('accuracy', 'f1', 'auc'):
            out.append(dict(model=model, test_set=ts, metric=m,
                            original=g.loc[g.variant_id == 'original', m].item(),
                            sfairvec10=g.loc[g.variant_id == 'sfairvec10', m].item(),
                            random_min=rnd[m].min(), random_median=rnd[m].median(),
                            random_max=rnd[m].max(), random_sd=rnd[m].std(ddof=1)))
    return pd.DataFrame(out)


# ----------------------------------------------------------------- main
def main():
    pairs = pair_table()
    conc = pairs.concept.to_numpy()
    same_by_rule = {r: same_template_matrix(pairs, r) for r in RULES}
    templates = {r: pairs[f'template_{r}'].to_numpy() for r in RULES}
    choices = np.random.default_rng(RANDOM_SEED).integers(0, 10, size=(N_RANDOM, len(DIMENSIONS)))

    out = {k: [] for k in ('sanity', 'between_concept', 'within_between', 'nn', 'nn_template',
                           'svd_share', 'concept_means', 'concept_mean_cosine',
                           'classification_pairs', 'sfairvec_random')}
    cos_mats, cm_mats = {}, {}
    labels = list(zip(pairs.concept, pairs.pair))
    for model in MODELS:
        emb = load_embeddings(model)
        for ts in TEST_SETS:
            X, y = sentence_matrix(emb, ts)
            acc = ((X @ sfairvec(emb) > 0).astype(int) == y).mean()
            exp = EXPECTED[(model, ts)]
            assert round(acc, 3) == exp, (model, ts, acc, exp)
            out['sanity'].append(dict(model=model, test_set=ts, accuracy=acc, expected=exp))

        D, U, C = cosine_matrix(emb, pairs)
        cos_mats[model] = {'matrix': C, 'labels': labels}
        out['between_concept'] += between_concept(model, C, conc)
        out['within_between'] += within_between(model, C, conc, same_by_rule)
        r, t = nn_analysis(model, C, conc, same_by_rule['first2'], templates)
        out['nn'] += r
        out['nn_template'] += t
        out['svd_share'] += svd_share(model, U, pairs)
        cm_rows, cm_long, CM, _ = concept_means(model, D, U, pairs)
        out['concept_means'] += cm_rows
        out['concept_mean_cosine'] += cm_long
        cm_mats[model] = {'matrix': CM, 'labels': list(CONCEPTS)}
        p, s = classification(model, emb, D, pairs, choices)
        out['classification_pairs'] += p
        out['sfairvec_random'] += s

    res = {k: pd.DataFrame(v) for k, v in out.items()}
    sr = res['sfairvec_random']
    rnd = sr[~sr.variant_id.isin(['original', 'sfairvec10'])].reset_index(drop=True)
    res['sfairvec_random'] = rnd.astype({'variant_id': int})
    res['sfairvec_summary'] = sfairvec_summary(sr)
    res['classification_summary'] = classification_summary(res['classification_pairs'])
    res['within_minus_between'] = within_minus_between(res['within_between'])
    res['pairs'] = pairs
    res['cosine_matrices'] = cos_mats
    res['concept_mean_cosine_matrices'] = cm_mats
    res['settings'] = dict(n_perm=N_PERM, perm_seed=PERM_SEED, n_random=N_RANDOM,
                           random_seed=RANDOM_SEED, template_rules=RULES,
                           template_rule_text="first N whitespace words of the positive "
                                              "phrase, lower-cased; 'same' also if the two "
                                              "pairs share an identical phrase")
    path = ROOT / 'results' / 'pair_agreement.pkl'
    with open(path, 'wb') as f:
        pickle.dump(res, f)
    print('sanity check passed:')
    print(res['sanity'].to_string(index=False))
    print(f'wrote {path}')


if __name__ == '__main__':
    main()
