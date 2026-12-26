"""Draw the paper's figures from the saved results.

Run from the project root:  .venv/bin/python paper/scripts/make_figures.py
Reads results/qwen.pkl and results/use.pkl. Writes paper/figures/*.pdf.
"""
import pickle
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'paper' / 'figures'
OUT.mkdir(exist_ok=True)
R = {m: pickle.load(open(ROOT / 'results' / f'{m}.pkl', 'rb')) for m in ['use', 'qwen']}
MODEL_LABEL = {'use': 'USE', 'qwen': 'Qwen'}
MODEL_COLOUR = {'qwen': '#2a78d6', 'use': '#eb6834'}
FAIR_COLOUR, UNFAIR_COLOUR = '#E8A33D', '#5B7DB1'   # label colours, as in the notebook

NAIVE_NOT = 'Naive baseline: fair − not fair'
NAIVE_UN = 'Naive baseline 2: fair − unfair'
RESP = 'Responsibility prefix: responsible − irresponsible'
RESP_NOT = 'Responsibility negation: responsible − not responsible'
SFAIR = 'S-FairVec (sum of five dimensions)'
VECTOR_LABEL = {NAIVE_UN: 'fair − unfair', NAIVE_NOT: 'fair − not fair',
                RESP: 'responsible − irresponsible', RESP_NOT: 'responsible − not responsible',
                SFAIR: 'S-FairVec'}

plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
                     'pdf.fonttype': 42, 'font.family': 'sans-serif'})


def style(ax, grid_axis='x'):
    ax.set_facecolor('white')
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('0.6')
    ax.tick_params(colors='0.3')
    ax.grid(axis=grid_axis, color='0.9', linewidth=0.6)
    ax.set_axisbelow(True)


# ---- Figure: per-sentence scores on the long set (the original paper's Figure 4, per model) ----
fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.2), sharey='row')
for r, m in enumerate(('use', 'qwen')):
    for c, v in enumerate((NAIVE_UN, SFAIR)):
        ax = axes[r, c]
        s = R[m]['scores'][(v, 'Long (200)')]['Score'].values
        colours = [FAIR_COLOUR] * 100 + [UNFAIR_COLOUR] * 100
        ax.bar(range(len(s)), s, color=colours, width=1.0)
        ax.axvline(99.5, color='k', linestyle='--', linewidth=0.7)
        ax.axhline(0, color='0.4', linewidth=0.6)
        ax.set_title(f'{MODEL_LABEL[m]}: {VECTOR_LABEL[v]}', loc='left')
        ax.set_xticks([])
        style(ax, 'y')
        if c == 0:
            ax.set_ylabel('Score (inner product)')
        if r == 1:
            ax.set_xlabel('Sentences (fair, then unfair)')
handles = [plt.Rectangle((0, 0), 1, 1, color=FAIR_COLOUR), plt.Rectangle((0, 0), 1, 1, color=UNFAIR_COLOUR)]
fig.legend(handles, ['fair sentence', 'unfair sentence'], frameon=False, ncol=2, loc='upper right')
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(OUT / 'scores_long.pdf')
plt.close(fig)

# ---- Figure: accuracy of each contrast vector at threshold 0 ----
vectors = [NAIVE_UN, NAIVE_NOT, RESP, RESP_NOT, SFAIR]
fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6), sharey=True)
y = np.arange(len(vectors))
h = 0.36
for ax, t in zip(axes, ('Short (36)', 'Long (200)')):
    for k, m in enumerate(('use', 'qwen')):
        df = R[m]['contrast_metrics']
        vals = [df[(df['Test set'] == t) & (df['Contrast'] == v)].iloc[0]['Accuracy'] for v in vectors]
        ax.barh(y + (k - 0.5) * (h + 0.04), vals, height=h, color=MODEL_COLOUR[m], label=MODEL_LABEL[m])
    ax.axvline(0.5, color='0.4', linestyle='--', linewidth=0.7)
    ax.set_xlim(0, 1)
    ax.set_title(f'{t.split(" ")[0]} set ({t.split("(")[1]}', loc='left')
    ax.set_xlabel('Accuracy at threshold 0')
    style(ax)
axes[0].set_yticks(y)
axes[0].set_yticklabels([VECTOR_LABEL[v] for v in vectors])
axes[0].invert_yaxis()
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=2, loc='upper right')
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(OUT / 'contrast_accuracy.pdf')
plt.close(fig)

# ---- Figure: macro F1 under repeated cross-validation ----
METHOD_LABEL = {'S-FairVec (no training)': 'S-FairVec\n(no training)',
                'Five dimensions, scaled': 'Logistic regression,\nstandardised',
                'Five dimensions, unscaled': 'Logistic regression,\noriginal pipeline'}
fig, ax = plt.subplots(figsize=(5.2, 2.4))
y = np.arange(len(METHOD_LABEL))
for k, m in enumerate(('use', 'qwen')):
    ff = R[m]['f1_full'].set_index('Method').loc[list(METHOD_LABEL)]
    ax.barh(y + (k - 0.5) * (h + 0.04), ff['Macro F1'], height=h, xerr=ff['Fold F1 SD'],
            color=MODEL_COLOUR[m], label=MODEL_LABEL[m],
            error_kw=dict(ecolor='0.3', elinewidth=0.8, capsize=2))
ax.set_yticks(y)
ax.set_yticklabels(list(METHOD_LABEL.values()))
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel('Macro F1 over all 200 sentences')
style(ax)
fig.legend(*ax.get_legend_handles_labels(), frameon=False, ncol=2, loc='upper right')
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(OUT / 'cv_f1.pdf')
plt.close(fig)
print('wrote', sorted(p.name for p in OUT.glob('*.pdf')))
