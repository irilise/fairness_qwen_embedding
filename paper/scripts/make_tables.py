"""Write the paper's LaTeX tables from the saved results.

Run from the project root:  .venv/bin/python paper/scripts/make_tables.py
Reads results/qwen.pkl, results/use.pkl (from the main notebook) and results/extra.pkl
(from extra_analysis.py). Writes paper/tables/*.tex, which main.tex \\input's.
"""
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'paper' / 'tables'
OUT.mkdir(exist_ok=True)
R = {m: pickle.load(open(ROOT / 'results' / f'{m}.pkl', 'rb')) for m in ['use', 'qwen']}
X = pickle.load(open(ROOT / 'results' / 'extra.pkl', 'rb'))

NAIVE_NOT = 'Naive baseline: fair − not fair'
NAIVE_UN = 'Naive baseline 2: fair − unfair'
RESP = 'Responsibility prefix: responsible − irresponsible'
RESP_NOT = 'Responsibility negation: responsible − not responsible'
SFAIR = 'S-FairVec (sum of five dimensions)'
VECTOR_LABEL = {
    NAIVE_UN: r'fair $-$ unfair', NAIVE_NOT: r'fair $-$ not fair',
    RESP: r'responsible $-$ irresponsible', RESP_NOT: r'responsible $-$ not responsible',
    SFAIR: 'S-FairVec',
}
SHORT, LONG = 'Short (36)', 'Long (200)'


def f(x, d=3):
    return '--' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.{d}f}'


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float('nan')


def acc(row):
    return (row['TP'] + row['TN']) / (row['TP'] + row['TN'] + row['FP'] + row['FN'])


def contrast(model, test_set, vector):
    df = R[model]['contrast_metrics']
    return df[(df['Test set'] == test_set) & (df['Contrast'] == vector)].iloc[0]


def write(name, text):
    (OUT / name).write_text(text)
    print('wrote', name)


# ---- Table: replication check against the numbers reported in the original paper ----
def wording(model, label):
    df = X[model]['wording']
    return df[(df['Test set'] == LONG) & (df['Wording'] == label)].iloc[0]


def crow(model, vector):
    r = contrast(model, LONG, vector)
    return f1(r['TP'], r['FP'], r['FN'])


rows = [
    (r'fair $-$ unfair, F1', '0.552', crow('use', NAIVE_UN), crow('qwen', NAIVE_UN)),
    (r'S-FairVec, F1 (code wording)', '0.810', crow('use', SFAIR), crow('qwen', SFAIR)),
    (r'S-FairVec, F1 (paper wording)', '--',
     *[f1(wording(m, 'Paper wording')['TP'], wording(m, 'Paper wording')['FP'],
          wording(m, 'Paper wording')['FN']) for m in ('use', 'qwen')]),
    (r'Correlation of S-FairVec with VADER', '0.66',
     *[R[m]['headline']['VADER vs S-FairVec correlation, long'] for m in ('use', 'qwen')]),
    (r'Variance explained by first two PCs', '0.74',
     *[R[m]['headline']['PCA PC1 + PC2 explained variance'] for m in ('use', 'qwen')]),
    (r'Logistic regression, F1 (1:7 split)', '0.862',
     *[R[m]['headline']['Logistic regression macro F1, test (29)'] for m in ('use', 'qwen')]),
]
body = '\n'.join(f'    {a} & {b} & {f(c)} & {f(d)} \\\\' for a, b, c, d in rows)
write('replication.tex', rf"""\begin{{tabular}}{{lccc}}
    \toprule
    Result (200-sentence set) & Original (USE) & Our USE rerun & Qwen \\
    \midrule
{body}
    \bottomrule
\end{{tabular}}
""")

# ---- Table: contrast vectors at threshold 0 ----
lines = []
for v in [NAIVE_UN, NAIVE_NOT, RESP, RESP_NOT, SFAIR]:
    cells = []
    for t in (SHORT, LONG):
        for m in ('use', 'qwen'):
            r = contrast(m, t, v)
            cells += [f(r['Accuracy']), f(f1(r['TP'], r['FP'], r['FN']))]
    lines.append(f'    {VECTOR_LABEL[v]} & ' + ' & '.join(cells) + r' \\')
write('contrast.tex', r"""\begin{tabular}{lcccccccc}
    \toprule
    & \multicolumn{4}{c}{Short set (36)} & \multicolumn{4}{c}{Long set (200)} \\
    \cmidrule(lr){2-5} \cmidrule(lr){6-9}
    & \multicolumn{2}{c}{USE} & \multicolumn{2}{c}{Qwen} & \multicolumn{2}{c}{USE} & \multicolumn{2}{c}{Qwen} \\
    \cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9}
    Contrast vector & Acc. & F1 & Acc. & F1 & Acc. & F1 & Acc. & F1 \\
    \midrule
""" + '\n'.join(lines) + r"""
    \bottomrule
\end{tabular}
""")

# ---- Table: confusion counts of S-FairVec and fair - unfair on the long set ----
lines = []
for v in [NAIVE_UN, SFAIR]:
    for m, label in (('use', 'USE'), ('qwen', 'Qwen')):
        r = contrast(m, LONG, v)
        lines.append(f"    {VECTOR_LABEL[v]} & {label} & {r['TP']} & {r['FN']} & {r['TN']} & {r['FP']} & "
                     f"{f(r['Recall (fair)'])} & {f(r['Recall (unfair)'])} \\\\")
write('confusion.tex', r"""\begin{tabular}{llcccccc}
    \toprule
    & & \multicolumn{2}{c}{Fair sentences} & \multicolumn{2}{c}{Unfair sentences} & \multicolumn{2}{c}{Recall} \\
    \cmidrule(lr){3-4} \cmidrule(lr){5-6} \cmidrule(lr){7-8}
    Contrast vector & Model & Correct & Missed & Correct & Missed & Fair & Unfair \\
    \midrule
""" + '\n'.join(lines) + r"""
    \bottomrule
\end{tabular}
""")

# ---- Table: wording sensitivity of the responsibility phrases ----
lines = []
for m, label in (('use', 'USE'), ('qwen', 'Qwen')):
    for w, wl in (('Code wording', r"``is was (ir)responsible'' (code)"),
                  ('Paper wording', r"``it was very (ir)responsible'' (paper)")):
        r = wording(m, w)
        lines.append(f"    {label} & {wl} & {r['TP']} & {r['FP']} & {r['FN']} & {r['TN']} & "
                     f"{f(acc(r))} & {f(f1(r['TP'], r['FP'], r['FN']))} \\\\")
write('wording.tex', r"""\begin{tabular}{llcccccc}
    \toprule
    Model & Responsibility wording & TP & FP & FN & TN & Acc. & F1 \\
    \midrule
    Original (USE) & as reported in \citet{izzidien2021measuringtextsfairnessdimensions} & 74 & 9 & 26 & 81 & 0.775 & 0.809 \\
""" + '\n'.join(lines) + r"""
    \bottomrule
\end{tabular}
""")

# ---- Table: classifiers trained on each feature set ----
CLF_LABEL = {
    'Five dimensions, unscaled (classifier above)': 'Five dimensions (original pipeline)',
    'Five dimensions, scaled': 'Five dimensions, standardised',
    NAIVE_UN: VECTOR_LABEL[NAIVE_UN], NAIVE_NOT: VECTOR_LABEL[NAIVE_NOT],
    RESP: VECTOR_LABEL[RESP], RESP_NOT: VECTOR_LABEL[RESP_NOT], SFAIR: 'S-FairVec score',
}
lines = []
for k, label in CLF_LABEL.items():
    cells = []
    for t in ('Held-out long (29)', SHORT):
        for m in ('use', 'qwen'):
            df = R[m]['classifier_metrics']
            cells.append(f(df[(df['Test set'] == t) & (df['Feature set'] == k)].iloc[0]['Accuracy']))
    lines.append(f'    {label} & ' + ' & '.join(cells) + r' \\')
    if k == 'Five dimensions, scaled':
        lines.append(r'    \addlinespace')
write('classifier.tex', r"""\begin{tabular}{lcccc}
    \toprule
    & \multicolumn{2}{c}{Held-out long (29)} & \multicolumn{2}{c}{Short set (36)} \\
    \cmidrule(lr){2-3} \cmidrule(lr){4-5}
    Features & USE & Qwen & USE & Qwen \\
    \midrule
""" + '\n'.join(lines) + r"""
    \bottomrule
\end{tabular}
""")

# ---- Table: repeated cross-validation ----
CV_LABEL = {'S-FairVec (no training)': 'S-FairVec, threshold 0 (no training)',
            'Five dimensions, scaled': 'Logistic regression, standardised',
            'Five dimensions, unscaled': 'Logistic regression, original pipeline'}
lines = []
for m, label in (('use', 'USE'), ('qwen', 'Qwen')):
    cv = R[m]['cv_metrics'].set_index('Method')
    ff = R[m]['f1_full'].set_index('Method')
    for k, kl in CV_LABEL.items():
        lines.append(f"    {label} & {kl} & {f(cv.loc[k, 'Mean fold accuracy'])} & {f(cv.loc[k, 'SD across folds'])} & "
                     f"{f(ff.loc[k, 'F1 (fair)'])} & {f(ff.loc[k, 'F1 (unfair)'])} & {f(ff.loc[k, 'Macro F1'])} \\\\")
    if m == 'use':
        lines.append(r'    \addlinespace')
write('cv.tex', r"""\begin{tabular}{llccccc}
    \toprule
    & & \multicolumn{2}{c}{Fold accuracy} & \multicolumn{3}{c}{F1 (pooled)} \\
    \cmidrule(lr){3-4} \cmidrule(lr){5-7}
    Model & Method & Mean & SD & Fair & Unfair & Macro \\
    \midrule
""" + '\n'.join(lines) + r"""
    \bottomrule
\end{tabular}
""")

# ---- Table: single dimension vectors ----
lines = []
for d in ['Responsibility', 'Emotion', 'Public benefit', 'Personal benefit', 'Consequence']:
    cells = []
    for t in (SHORT, LONG):
        for m in ('use', 'qwen'):
            df = X[m]['dims']
            r = df[(df['Test set'] == t) & (df['Dimension'] == d)].iloc[0]
            cells += [f(acc(r)), f(r['TP'] / (r['TP'] + r['FN']), 2), f(r['TN'] / (r['TN'] + r['FP']), 2)]
    lines.append(f'    {d} & ' + ' & '.join(cells) + r' \\')
cells = []
for t in (SHORT, LONG):
    for m in ('use', 'qwen'):
        r = contrast(m, t, SFAIR)
        cells += [f(r['Accuracy']), f(r['Recall (fair)'], 2), f(r['Recall (unfair)'], 2)]
lines += [r'    \midrule', '    S-FairVec (sum) & ' + ' & '.join(cells) + r' \\']
write('dimensions.tex', r"""\begin{tabular}{lcccccccccccc}
    \toprule
    & \multicolumn{6}{c}{Short set (36)} & \multicolumn{6}{c}{Long set (200)} \\
    \cmidrule(lr){2-7} \cmidrule(lr){8-13}
    & \multicolumn{3}{c}{USE} & \multicolumn{3}{c}{Qwen} & \multicolumn{3}{c}{USE} & \multicolumn{3}{c}{Qwen} \\
    \cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10} \cmidrule(lr){11-13}
    Dimension & Acc. & R$_f$ & R$_u$ & Acc. & R$_f$ & R$_u$ & Acc. & R$_f$ & R$_u$ & Acc. & R$_f$ & R$_u$ \\
    \midrule
""" + '\n'.join(lines) + r"""
    \bottomrule
\end{tabular}
""")

# ---- Appendix: per-sentence S-FairVec scores ----
def tex_escape(s):
    for a, b in (('\\', r'\textbackslash{}'), ('&', r'\&'), ('%', r'\%'), ('$', r'\$'), ('#', r'\#'), ('_', r'\_')):
        s = s.replace(a, b)
    return s.strip()


for t, n_fair, name in ((SHORT, 18, 'scores_short.tex'), (LONG, 100, 'scores_long.tex')):
    u = R['use']['scores'][(SFAIR, t)]
    q = R['qwen']['scores'][(SFAIR, t)]
    assert list(u['Sentence']) == list(q['Sentence'])
    lines = []
    for i, (s, us, qs) in enumerate(zip(u['Sentence'], u['Score'], q['Score'])):
        label = 'fair' if i < n_fair else 'unfair'
        wrong = lambda x: (x > 0) != (i < n_fair)
        cell = lambda x: (r'\textbf{%s}' % f'{x:+.3f}') if wrong(x) else f'{x:+.3f}'
        lines.append(f'    {i + 1} & {tex_escape(s)} & {label} & {cell(us)} & {cell(qs)} \\\\')
    write(name, '\n'.join(lines) + '\n')
