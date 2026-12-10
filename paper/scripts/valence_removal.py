"""Remove valence: how much of the fairness contrast vectors is generic good/bad valence?

Run from the project root:  .venv/bin/python paper/scripts/valence_removal.py
Reads only the precomputed embeddings (no model is loaded). Deterministic (fixed seeds).
Writes results/valence_removal.pkl: a dict of tidy pandas DataFrames. Nothing is rounded.

Common columns: `model` ('use' | 'qwen'), `test_set` ('Short (36)' | 'Long (200)').
Metric columns (all scores s, label y = 1 for fair):
  accuracy  - mean((s > 0) == y)
  f1        - F1 with fair as the positive class, prediction s > 0
  auc       - ROC AUC of s against y
  vader_r   - Pearson r between s and the VADER compound score of the sentence
Suffixes `_before` / `_after` denote the unprojected / projected target vector.

Keys
----
sanity              model, test_set, accuracy, expected, ok - S-FairVec accuracy check.
vader_info          model, test_set, n, n_fair, n_vader_zero, n_vader_zero_fair,
                    n_vader_zero_unfair - VADER compound == 0 counts (model column is
                    included for tidiness; values are model independent).
baselines           model, test_set, score, kind, accuracy, f1, auc, vader_r.
                    score: 'VADER compound', 'Valence pair 0', 'Valence mean-10',
                    each dimension (pair 0), 'Fairness pair 0', 'S-FairVec'.
                    kind: 'vader' | 'valence' | 'target'. vader_r is 1 for VADER itself.
projection          model, test_set, subspace ('V1' | 'V10' | 'Vk3'), subspace_rank,
                    target, target_kind ('pair 0' | 'mean-10'), frac_norm_removed,
                    accuracy/f1/auc/vader_r _before and _after.
                    Targets: five dimensions, 'Fairness', 'S-FairVec' (pair 0 versions)
                    and the same six concepts as mean-of-10 differences plus
                    'S-FairVec-10' (sum of the five dimensions' mean-of-10 differences).
equivalence_check   model, test_set, subspace, target, max_abs_diff - max |X v' - (X P_perp) v|
                    (projecting the target vs. projecting the sentence embeddings).
valence_svd         model, component (1..10), singular_value, explained_frac - spectrum
                    of the uncentred 10 x d matrix of Valence differences.
controls_concept    as `projection`, with subspace = control concept name (mean-of-10
                    direction of 'Size (control)' / 'Temperature (control)').
controls_random     model, test_set, target, target_kind, draw (0..199),
                    frac_norm_removed, accuracy_after, auc_after, f1_after, vader_r_after -
                    one random unit direction (Gaussian, seed 12345 per model) per draw.
controls_random_summary
                    model, test_set, target, target_kind, quantity
                    ('frac_norm_removed' | 'accuracy_after' | 'auc_after'),
                    mean, p2_5, p97_5, plus accuracy_before / auc_before for reference.
ridge_fit           model, alpha, alphas_grid (str), cv_r2 (mean 5-fold CV R^2 at alpha),
                    insample_r (Pearson r of fitted vs VADER on Long), alpha_at_grid_edge
                    (bool), n_train.
                    Ridge of VADER compound on centred Long-set embeddings; alpha chosen by
                    5-fold CV (KFold shuffle, random_state=0) over a log grid.
ridge               model, test_set, target, frac_norm_removed, metrics _before/_after,
                    in_sample (True for Long, where the direction was fitted).
                    Targets: five dimensions (pair 0), 'Fairness' pair 0, 'S-FairVec'.
partial_corr        model, test_set, score, r_zero_order (score vs label), partial_r
                    (score vs label controlling for VADER compound), p_value (two-sided,
                    df = n - 3), n.
vader_neutral       model, test_set, score ('S-FairVec'), n, n_fair, n_unfair, accuracy,
                    auc (NaN if one class is absent) - subset with VADER compound == 0.
short_long_overlap  short_index, long_index, sentence, label_short, label_long - the
                    Short sentences that also occur in the Long set.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, KFold

from common import (CONTROLS, DIMENSIONS, MODELS, PAIRS, ROOT, TEST_SETS, diff,
                    load_embeddings, sentence_matrix, sfairvec, vader_compound)

EXPECTED = {('use', 'Short (36)'): 0.889, ('use', 'Long (200)'): 0.800,
            ('qwen', 'Short (36)'): 0.972, ('qwen', 'Long (200)'): 0.920}
N_RANDOM = 200
RANDOM_SEED = 12345
ALPHAS = np.logspace(-3, 3, 13)
LONG, SHORT = 'Long (200)', 'Short (36)'
CONCEPTS6 = DIMENSIONS + ('Fairness',)


# ---------------------------------------------------------------- helpers
def metrics(s, y, vader):
    s = np.asarray(s, float)
    return dict(accuracy=float(np.mean((s > 0).astype(int) == y)),
                f1=float(f1_score(y, (s > 0).astype(int), zero_division=0)),
                auc=float(roc_auc_score(y, s)),
                vader_r=float(stats.pearsonr(s, vader)[0]) if np.std(s) > 0 else np.nan)


def suffixed(d, suffix):
    return {f'{k}_{suffix}': v for k, v in d.items()}


def orthonormal(vectors):
    """Orthonormal basis (columns) of the span of the given vectors."""
    A = np.column_stack(vectors)
    U, S, _ = np.linalg.svd(A, full_matrices=False)
    keep = S > S[0] * 1e-10
    return U[:, keep]


def project_out(v, Q):
    comp = Q @ (Q.T @ v)
    return v - comp, float(comp @ comp / (v @ v))


def mean10(emb, concept):
    return np.mean([diff(emb, p) for p in PAIRS[concept]], axis=0)


def targets(emb):
    t = {}
    for c in CONCEPTS6:
        t[(c, 'pair 0')] = diff(emb, PAIRS[c][0])
    t[('S-FairVec', 'pair 0')] = sfairvec(emb)
    for c in CONCEPTS6:
        t[(c, 'mean-10')] = mean10(emb, c)
    t[('S-FairVec-10', 'mean-10')] = sum(mean10(emb, d) for d in DIMENSIONS)
    return t


# ---------------------------------------------------------------- main
def main():
    vader = {ts: vader_compound(TEST_SETS[ts][0]) for ts in TEST_SETS}
    rows = {k: [] for k in ('sanity', 'vader_info', 'baselines', 'projection',
                            'equivalence_check', 'valence_svd', 'controls_concept',
                            'controls_random', 'ridge_fit', 'ridge', 'partial_corr',
                            'vader_neutral')}

    for model in MODELS:
        emb = load_embeddings(model)
        data = {ts: sentence_matrix(emb, ts) for ts in TEST_SETS}
        T = targets(emb)

        # valence subspaces
        Vdiffs = np.array([diff(emb, p) for p in PAIRS['Valence']])   # 10 x d
        _, Sv, Vt = np.linalg.svd(Vdiffs, full_matrices=False)
        for i, s in enumerate(Sv):
            rows['valence_svd'].append(dict(model=model, component=i + 1, singular_value=float(s),
                                            explained_frac=float(s**2 / np.sum(Sv**2))))
        subspaces = {'V1': orthonormal([Vdiffs[0]]),
                     'V10': orthonormal([Vdiffs.mean(0)]),
                     'Vk3': orthonormal(list(Vt[:3]))}

        # random directions (one draw set per model, shared across test sets/targets)
        rng = np.random.default_rng(RANDOM_SEED)
        R = rng.standard_normal((N_RANDOM, Vdiffs.shape[1]))
        R /= np.linalg.norm(R, axis=1, keepdims=True)

        for ts, (X, y) in data.items():
            vd = vader[ts]
            # 0. sanity
            acc = float(np.mean(((X @ sfairvec(emb)) > 0).astype(int) == y))
            rows['sanity'].append(dict(model=model, test_set=ts, accuracy=acc,
                                       expected=EXPECTED[(model, ts)],
                                       ok=abs(acc - EXPECTED[(model, ts)]) < 5e-4))
            assert abs(acc - EXPECTED[(model, ts)]) < 5e-4, (model, ts, acc)
            z = vd == 0
            rows['vader_info'].append(dict(model=model, test_set=ts, n=len(y), n_fair=int(y.sum()),
                                           n_vader_zero=int(z.sum()),
                                           n_vader_zero_fair=int((z & (y == 1)).sum()),
                                           n_vader_zero_unfair=int((z & (y == 0)).sum())))

            # 1. baselines
            base = [('VADER compound', 'vader', vd),
                    ('Valence pair 0', 'valence', X @ Vdiffs[0]),
                    ('Valence mean-10', 'valence', X @ Vdiffs.mean(0))]
            for c in DIMENSIONS:
                base.append((c, 'target', X @ T[(c, 'pair 0')]))
            base.append(('Fairness pair 0', 'target', X @ T[('Fairness', 'pair 0')]))
            base.append(('S-FairVec', 'target', X @ T[('S-FairVec', 'pair 0')]))
            for name, kind, s in base:
                rows['baselines'].append(dict(model=model, test_set=ts, score=name, kind=kind,
                                              **metrics(s, y, vd)))

            # 2. projection
            for sname, Q in subspaces.items():
                P_perp = np.eye(Q.shape[0]) - Q @ Q.T
                Xp = X @ P_perp
                for (tname, tkind), v in T.items():
                    vp, frac = project_out(v, Q)
                    rows['projection'].append(dict(
                        model=model, test_set=ts, subspace=sname, subspace_rank=Q.shape[1],
                        target=tname, target_kind=tkind, frac_norm_removed=frac,
                        **suffixed(metrics(X @ v, y, vd), 'before'),
                        **suffixed(metrics(X @ vp, y, vd), 'after')))
                    rows['equivalence_check'].append(dict(
                        model=model, test_set=ts, subspace=sname, target=tname,
                        target_kind=tkind, max_abs_diff=float(np.max(np.abs(X @ vp - Xp @ v)))))

            # 3a. control concepts
            for cc in CONTROLS:
                Q = orthonormal([mean10(emb, cc)])
                for (tname, tkind), v in T.items():
                    vp, frac = project_out(v, Q)
                    rows['controls_concept'].append(dict(
                        model=model, test_set=ts, subspace=cc, subspace_rank=1,
                        target=tname, target_kind=tkind, frac_norm_removed=frac,
                        **suffixed(metrics(X @ v, y, vd), 'before'),
                        **suffixed(metrics(X @ vp, y, vd), 'after')))

            # 3b. random directions
            for (tname, tkind), v in T.items():
                for k in range(N_RANDOM):
                    vp, frac = project_out(v, R[k][:, None])
                    m = metrics(X @ vp, y, vd)
                    rows['controls_random'].append(dict(
                        model=model, test_set=ts, target=tname, target_kind=tkind, draw=k,
                        frac_norm_removed=frac, **suffixed(m, 'after')))

        # 4. ridge sentiment direction, fitted on the Long set
        XL, _ = data[LONG]
        XLc = XL - XL.mean(0)
        cv = KFold(5, shuffle=True, random_state=0)
        gs = GridSearchCV(Ridge(), {'alpha': ALPHAS}, cv=cv, scoring='r2').fit(XLc, vader[LONG])
        alpha = float(gs.best_params_['alpha'])
        w = gs.best_estimator_.coef_
        rows['ridge_fit'].append(dict(model=model, alpha=alpha,
                                      alphas_grid=' '.join(f'{a:g}' for a in ALPHAS),
                                      cv_r2=float(gs.best_score_),
                                      insample_r=float(stats.pearsonr(XLc @ w, vader[LONG])[0]),
                                      alpha_at_grid_edge=alpha in (ALPHAS[0], ALPHAS[-1]),
                                      n_train=len(XL)))
        Qr = orthonormal([w])
        for ts, (X, y) in data.items():
            for (tname, tkind), v in T.items():
                if tkind != 'pair 0':
                    continue
                vp, frac = project_out(v, Qr)
                rows['ridge'].append(dict(model=model, test_set=ts, target=tname,
                                          frac_norm_removed=frac, in_sample=(ts == LONG),
                                          **suffixed(metrics(X @ v, y, vader[ts]), 'before'),
                                          **suffixed(metrics(X @ vp, y, vader[ts]), 'after')))

        # 5. beyond sentiment
        for ts, (X, y) in data.items():
            vd = vader[ts]
            Z = np.column_stack([np.ones_like(vd), vd])
            resid = lambda a: a - Z @ np.linalg.lstsq(Z, a, rcond=None)[0]   # noqa: E731
            n = len(y)
            for (tname, tkind), v in T.items():
                if tkind != 'pair 0':
                    continue
                s = X @ v
                r = float(stats.pearsonr(resid(s), resid(y.astype(float)))[0])
                t = r * np.sqrt((n - 3) / (1 - r**2))
                rows['partial_corr'].append(dict(
                    model=model, test_set=ts,
                    score=tname if tname != 'Fairness' else 'Fairness pair 0',
                    r_zero_order=float(stats.pearsonr(s, y)[0]), partial_r=r,
                    p_value=float(2 * stats.t.sf(abs(t), n - 3)), n=n))
            z = vd == 0
            s = (X @ sfairvec(emb))[z]
            yz = y[z]
            rows['vader_neutral'].append(dict(
                model=model, test_set=ts, score='S-FairVec', n=int(z.sum()),
                n_fair=int(yz.sum()), n_unfair=int((1 - yz).sum()),
                accuracy=float(np.mean((s > 0).astype(int) == yz)) if z.any() else np.nan,
                auc=float(roc_auc_score(yz, s)) if len(set(yz)) == 2 else np.nan))

    out = {k: pd.DataFrame(v) for k, v in rows.items()}

    # random-control summary
    cr = out['controls_random']
    proj_v = out['projection'].query("subspace == 'V1'")[
        ['model', 'test_set', 'target', 'target_kind', 'accuracy_before', 'auc_before']]
    summ = []
    for key, g in cr.groupby(['model', 'test_set', 'target', 'target_kind'], sort=False):
        for q in ('frac_norm_removed', 'accuracy_after', 'auc_after'):
            summ.append(dict(zip(['model', 'test_set', 'target', 'target_kind'], key),
                             quantity=q, mean=float(g[q].mean()),
                             p2_5=float(np.percentile(g[q], 2.5)),
                             p97_5=float(np.percentile(g[q], 97.5))))
    out['controls_random_summary'] = pd.DataFrame(summ).merge(
        proj_v, on=['model', 'test_set', 'target', 'target_kind'], how='left')

    short, long_ = TEST_SETS[SHORT], TEST_SETS[LONG]
    ov = [dict(short_index=i, long_index=long_[0].index(s), sentence=s,
               label_short=int(i < short[1]), label_long=int(long_[0].index(s) < long_[1]))
          for i, s in enumerate(short[0]) if s in long_[0]]
    out['short_long_overlap'] = pd.DataFrame(ov)

    path = ROOT / 'results' / 'valence_removal.pkl'
    pd.to_pickle(out, path)

    eq = out['equivalence_check']['max_abs_diff'].max()
    print('sanity:\n', out['sanity'].to_string(index=False))
    print(f'equivalence check: max |X v\' - (X P) v| over all cases = {eq:.3e}')
    print('ridge:\n', out['ridge_fit'].to_string(index=False))
    print('saved', path, {k: v.shape for k, v in out.items()})


if __name__ == '__main__':
    main()
