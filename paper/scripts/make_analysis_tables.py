"""Write the LaTeX tables for the analysis of what a phrase-pair difference represents.

Run from the project root:  .venv/bin/python paper/scripts/make_analysis_tables.py
Reads results/{pair_agreement,valence_removal,sum_and_sign}.pkl (written by the
scripts of the same names) and writes paper/tables/analysis_*.tex.
"""
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'paper' / 'tables'
P, V, S = (pickle.load(open(ROOT / 'results' / f'{n}.pkl', 'rb'))
           for n in ('pair_agreement', 'valence_removal', 'sum_and_sign'))

MODELS = ('use', 'qwen')
LONG = 'Long (200)'
DIMS = ['Responsibility', 'Emotion', 'Public benefit', 'Consequence', 'Personal benefit']
EVAL = DIMS + ['Fairness', 'Valence']
CTRL = ['Size (control)', 'Temperature (control)']
HEAD2 = r' & \multicolumn{%d}{c}{USE} & \multicolumn{%d}{c}{Qwen} \\'


def f(x, d=2):
    return f'{x:.{d}f}'


def one(df, **where):
    for k, v in where.items():
        df = df[df[k] == v]
    assert len(df) == 1, (where, len(df))
    return df.iloc[0]


def write(name, lines):
    (OUT / name).write_text('\n'.join(lines) + '\n')
    print('wrote', name)


# ---- 1. Agreement between the difference vectors of paraphrased pairs ----
def agreement_cells(model, concept):
    r = one(P['within_minus_between'], model=model, concept=concept,
            template_rule='none', relation='any')
    nn = one(P['nn'], model=model, concept=concept, variant='all')
    return [f(r['within']), f(r['other_evaluative']), f(r['controls']), f(nn['accuracy'])]


lines = [r'\begin{tabular}{lcccccccc}', r'\toprule', HEAD2 % (4, 4),
         r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}',
         'Concept' + ' & Same & Other eval. & Control & 1-NN' * 2 + r' \\', r'\midrule']
for c in EVAL + CTRL:
    if c == CTRL[0]:
        lines.append(r'\midrule')
    lines.append(' & '.join([c.replace(' (control)', '')] + sum((agreement_cells(m, c) for m in MODELS), [])) + r' \\')
lines += [r'\bottomrule', r'\end{tabular}']
write('analysis_agreement.tex', lines)


# ---- 2. One pair against the mean of ten pairs (long set) ----
def cls_cells(model, concept):
    a = one(P['classification_summary'], model=model, test_set=LONG, concept=concept, metric='accuracy')
    u = one(P['classification_summary'], model=model, test_set=LONG, concept=concept, metric='auc')
    return [f(a['pair0'], 3), f"{f(a['single_min'], 3)}--{f(a['single_max'], 3)}", f(a['mean10'], 3), f(u['mean10'], 3)]


def sfair_cells(model):
    a = one(P['sfairvec_summary'], model=model, test_set=LONG, metric='accuracy')
    u = one(P['sfairvec_summary'], model=model, test_set=LONG, metric='auc')
    return [f(a['original'], 3), f"{f(a['random_min'], 3)}--{f(a['random_max'], 3)}", f(a['sfairvec10'], 3), f(u['sfairvec10'], 3)]


lines = [r'\begin{tabular}{lcccccccc}', r'\toprule', HEAD2 % (4, 4),
         r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}',
         'Concept' + ' & Original & Range & Mean & AUC' * 2 + r' \\', r'\midrule']
for c in EVAL:
    if c == 'Fairness':
        lines.append(r'\midrule')
    lines.append(' & '.join([c] + sum((cls_cells(m, c) for m in MODELS), [])) + r' \\')
lines.append(r'\midrule')
lines.append(' & '.join(['Sum of five dimensions'] + sum((sfair_cells(m) for m in MODELS), [])) + r' \\')
lines += [r'\bottomrule', r'\end{tabular}']
write('analysis_pairs.tex', lines)


# ---- 3. Removing the valence direction (long set, AUC) ----
def base_cells(model, score):
    r = one(V['baselines'], model=model, test_set=LONG, score=score)
    return [f(r['auc'], 3), '--', '--', '--']


def proj_cells(model, target, kind):
    out = []
    for sub in ('V1', 'V10'):
        r = one(V['projection'], model=model, test_set=LONG, subspace=sub, target=target, target_kind=kind)
        if not out:
            out.append(f(r['auc_before'], 3))
        out.append(f(r['auc_after'], 3))
    out.append(f(r['frac_norm_removed']))
    return out


lines = [r'\begin{tabular}{lcccccccc}', r'\toprule', HEAD2 % (4, 4),
         r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}',
         'Score' + r' & Before & $-$1 pair & $-$10 pairs & Removed' * 2 + r' \\', r'\midrule']
for label, score in [('VADER sentiment', 'VADER compound'), (r'good $-$ bad', 'Valence pair 0'),
                     ('Valence, mean of 10 pairs', 'Valence mean-10')]:
    lines.append(' & '.join([label] + sum((base_cells(m, score) for m in MODELS), [])) + r' \\')
lines.append(r'\midrule')
for label, target, kind in ([('S-FairVec', 'S-FairVec', 'pair 0'),
                             ('S-FairVec, mean of 10 pairs', 'S-FairVec-10', 'mean-10'),
                             (r'fair $-$ unfair', 'Fairness', 'pair 0')]
                            + [(d, d, 'pair 0') for d in DIMS]):
    if label == DIMS[0]:
        lines.append(r'\midrule')
    lines.append(' & '.join([label] + sum((proj_cells(m, target, kind) for m in MODELS), [])) + r' \\')
lines += [r'\bottomrule', r'\end{tabular}']
write('analysis_valence.tex', lines)


# ---- 4. Difference, sum and single poles (long set, AUC, original wording) ----
REFS = ['difference', 'sum', 'positive pole', 'negative pole']
lines = [r'\begin{tabular}{lcccccccc}', r'\toprule', HEAD2 % (4, 4),
         r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}',
         'Phrase pair' + r' & $a-b$ & $a+b$ & $a$ & $b$' * 2 + r' \\', r'\midrule']
for label, concept in [(d, d) for d in DIMS] + [(r'fair, unfair', 'Fairness'), (r'good, bad', 'Valence'),
                                               ('Sum of five dimensions', 'Combination (5 dims)')]:
    if concept in ('Fairness', 'Combination (5 dims)'):
        lines.append(r'\midrule')
    cells = [f(one(S['partA'], model=m, test_set=LONG, concept=concept, pairs='pair 0', reference=r)['auc'], 3)
             for m in MODELS for r in REFS]
    lines.append(' & '.join([label] + cells) + r' \\')
lines += [r'\bottomrule', r'\end{tabular}']
write('analysis_sum.tex', lines)


# ---- 5. Reversing or dropping one dimension of S-FairVec (long set, accuracy at zero) ----
def sign_cells(model, d):
    L = S['leave_one_out']
    return [f(one(S['norms'], model=model, dimension=d)['norm']),
            f(one(S['contribution'], model=model, dimension=d)['cov_share']),
            f(one(L, model=model, test_set=LONG, variant=f'only {d}')['acc0'], 3),
            f(one(L, model=model, test_set=LONG, variant=f'without {d}')['acc0'], 3),
            f(one(L, model=model, test_set=LONG, variant=f'reversed {d}')['acc0'], 3)]


lines = [r'\begin{tabular}{lcccccccccc}', r'\toprule', HEAD2 % (5, 5),
         r'\cmidrule(lr){2-6}\cmidrule(lr){7-11}',
         'Dimension' + ' & Length & Share & Alone & Dropped & Reversed' * 2 + r' \\', r'\midrule']
for d in DIMS:
    lines.append(' & '.join([d] + sum((sign_cells(m, d) for m in MODELS), [])) + r' \\')
orig = [f(one(S['leave_one_out'], model=m, test_set=LONG, variant='original')['acc0'], 3) for m in MODELS]
lines += [r'\midrule',
          rf'All five (S-FairVec) & & & \multicolumn{{3}}{{c}}{{{orig[0]}}} & & & \multicolumn{{3}}{{c}}{{{orig[1]}}} \\',
          r'\bottomrule', r'\end{tabular}']
write('analysis_sign.tex', lines)


# ---- Appendix: the phrase pairs (rows of a longtable) ----
import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PAIRS  # noqa: E402

lines = []
for concept, pairs in PAIRS.items():
    for i, (pos, neg) in enumerate(pairs):
        lines.append(f"    {concept.replace(' (control)', '') if i == 0 else ''} & {pos} & {neg} \\\\")
    lines.append(r'    \addlinespace')
write('analysis_phrases.tex', lines[:-1])
