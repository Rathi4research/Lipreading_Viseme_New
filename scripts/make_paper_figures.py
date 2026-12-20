"""Figures for the paper, built from the result files (no hand-typed results except where a caption says so).

    python scripts/make_paper_figures.py --out-dir ../Lipreading_Artifact/figures [--with-models]

Data-only figures need results/ (training curves, evaluation JSONs). The model-based figures (gate weights, ambiguity) rerun
checkpoints on the Mac and cache their arrays in results/figure_cache/.
"""
import argparse
import glob
import json
import math
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
R = lambda *p: os.path.join(ROOT, 'results', *p)

COL = {'full': '#1f4e9c', 'static': '#e07b00', 'visual_word': '#2a9d5c', 'visual_only': '#7a7a7a', 'multi': '#1f4e9c',
       'single': '#8e44ad', 'entropy': '#c0392b', 'ambiguity': '#16a085'}
NAME = {'full': 'Full (gated multi-scale)', 'static': 'Static fusion', 'visual_word': 'Visual + word loss', 'visual_only': 'Visual-only'}
plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.25, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': 110, 'savefig.dpi': 200, 'savefig.bbox': 'tight', 'legend.frameon': False})


def save(fig, out, name):
    path = os.path.join(out, name)
    fig.savefig(path)
    plt.close(fig)
    print('wrote', path)


def load_curves():
    d = {}
    for k, f in (('full', 'grid_full'), ('static', 'grid_static'), ('visual_word', 'grid_visual_word'), ('visual_only', 'grid_visual_only')):
        d[k] = pd.read_csv(R('training_curves', f + '.csv'))
    return d


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0, c - h), min(1, c + h)


def utt_errors(path, col=2):
    from src.decoding import edit_distance
    r = json.load(open(path))
    e = np.array([edit_distance(c[1].split(), c[col].split()) for c in r['clips']], float)
    n = np.array([len(c[1].split()) for c in r['clips']], float)
    return e, n


def wer_ci(path, boots=2000, seed=0):
    e, n = utt_errors(path)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(e), (boots, len(e)))
    w = e[idx].sum(1) / n[idx].sum(1)
    return 100 * e.sum() / n.sum(), 100 * np.percentile(w, 2.5), 100 * np.percentile(w, 97.5)


# ---------------------------------------------------------------- Figure: architecture
def fig_architecture(out):
    fig, ax = plt.subplots(figsize=(11, 6.8))
    ax.set_xlim(0, 100)
    ax.set_ylim(-2, 64)
    ax.axis('off')

    def box(x, y, w, h, text, fc='#e8eef9', ec='#1f4e9c', fs=8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=1.0', fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs)

    def arrow(p, q, text=None, color='#333333', rad=0.0, dx=0.0, dy=1.1):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=10, color=color, lw=1.1, connectionstyle=f'arc3,rad={rad}'))
        if text:
            ax.text((p[0] + q[0]) / 2 + dx, (p[1] + q[1]) / 2 + dy, text, ha='center', fontsize=7.5, color=color)

    # ---- top row
    box(1, 46, 13, 13, 'Mouth crops\n$x_{1..T}$\n(aligned, 88x88)\n+ quality $q_t$', fc='#f3f3f3', ec='#555555')
    box(18, 46, 15, 13, 'LipROI gate\n+ 4 x 3D-conv\n+ spatial avg\n$\\rightarrow v_t$ (512)')
    box(37, 46, 15, 13, 'Conformer\n(4 blocks, d=256)\n$\\rightarrow h_t$')
    box(56, 52, 19, 8, 'Auxiliary viseme head\n$p_t=\\mathrm{softmax}(W_a h_t)$', fc='#fff3e0', ec='#e07b00', fs=7.5)
    box(56, 40, 19, 8, 'Intrinsic ambiguity\n$\\alpha_t=\\sum_v p_{t,v}\\,a(v)$', fc='#fff3e0', ec='#e07b00', fs=7.5)
    box(79, 44, 20, 16, 'Language model\n$s_t=p_tC$ (soft phonemes)\nphoneme transformer\nBiLSTM + cross-attention\n+ speaker embedding\n$\\rightarrow l_t$', fc='#e9f6ee', ec='#2a9d5c', fs=7.2)
    arrow((14, 52.5), (18, 52.5)); arrow((33, 52.5), (37, 52.5)); arrow((52, 55), (56, 56), color='#e07b00')
    arrow((65.5, 52), (65.5, 48.3), color='#e07b00')
    arrow((75, 57), (79, 55), '$s_t$', color='#2a9d5c', dy=1.6)

    # ---- fusion block
    ax.add_patch(FancyBboxPatch((8, 12), 84, 24, boxstyle='round,pad=0.3,rounding_size=1.2', fc='#f6f9ff', ec='#1f4e9c', lw=1.4, ls='--'))
    ax.text(9.5, 33.6, 'Multi-scale intrinsic-extrinsic fusion', fontsize=9, fontweight='bold', color='#1f4e9c')
    for i, sc in enumerate((1, 3, 5, 7)):
        x = 10 + i * 14.5
        box(x, 18, 13, 11, f'scale {sc}\n$w^{{{sc}}}_t=\\sigma(f_{{int}}(\\alpha_t)$\n$+f_{{ext}}(q_t))$\n$o^{{{sc}}}_t=F([(1-w)v;\\,w\\,l])$', fs=6.6)
    box(70, 18, 20, 11, 'Scale attention\n$\\beta_t=\\mathrm{softmax}(\\mathrm{MLP}[o^1;..;o^7])$\n$y_t=\\sum_s\\beta_{t,s}\\,o^s_t$', fc='#fdecea', ec='#c0392b', fs=7)
    for i in range(4):
        x = 10 + i * 14.5 + 13
        arrow((x, 23.5), (70 if i == 3 else x + 1.4, 23.5) if i == 3 else (x + 1.4, 23.5), None)
    ax.text(50, 14.4, 'effective language weight  $w^{eff}_t=\\sum_s\\beta_{t,s}\\,w^s_t$   (plain mean over scales: $\\bar w_t=\\frac{1}{4}\\sum_s w^s_t$)', ha='center', fontsize=7.8)
    # inputs into the fusion block (all end on its top border)
    arrow((44.5, 46), (30, 36.4), '$h_t$ (pooled per scale)', dx=-3, dy=-1.2)
    arrow((65.5, 40), (56, 36.4), '$\\alpha_t$', color='#e07b00', dx=-1.5)
    arrow((89, 44), (82, 36.4), '$l_t$', color='#2a9d5c', dx=2.2, dy=0)
    arrow((7.5, 46), (14, 36.4), '$q_t$', color='#555555', dx=-1.6, dy=-1)

    # ---- outputs
    box(1, 0, 26, 8.5, 'Decoding\ngreedy CTC | GRID-grammar Viterbi\nLRW 500-word lexicon + top-k', fc='#f3f3f3', ec='#555555', fs=7.2)
    box(32, 0, 31, 8.5, 'Heads on $y_t$\nCTC (28 symbols) | viseme | prior-guided phoneme\n(LM word head on $l_t$; auxiliary viseme head on $h_t$)', fc='#eef3fb', ec='#1f4e9c', fs=7.2)
    box(68, 0, 31, 8.5, 'Loss\nCTC + 0.5 viseme + 0.25 aux-viseme\n+ 0.5 phoneme + 0.25 word + 0.01 gate-entropy', fc='#eef3fb', ec='#1f4e9c', fs=7.2)
    arrow((80, 18), (50, 9), None)
    arrow((32, 4.2), (27.2, 4.2)); arrow((63, 4.2), (67.8, 4.2))
    ax.set_title('Model studied: conformer lip reader with a language model fused by a multi-scale ambiguity/quality gate', fontsize=10)
    save(fig, out, 'fig01_architecture.png')


# ---------------------------------------------------------------- training / validation curves
def fig_loss_curves(out, cur):
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    for k, d in cur.items():
        ax[0].plot(d.epoch, d.train_ctc_loss, color=COL[k], label=NAME[k])
        ax[1].plot(d.epoch, d.val_ctc_loss, color=COL[k], label=NAME[k])
        ax[2].plot(d.epoch, d.train_total_loss, color=COL[k], label=NAME[k])
    ax[0].set_title('Training CTC loss'); ax[1].set_title('Validation CTC loss (unseen s20, s22)'); ax[2].set_title('Training total loss')
    for a in ax:
        a.set_xlabel('epoch')
    ax[0].set_ylabel('loss'); ax[0].set_yscale('log'); ax[1].set_yscale('log')
    ax[2].text(0.97, 0.88, 'total loss has different terms\nper model (not comparable)', transform=ax[2].transAxes, fontsize=6.5, color='#555555', ha='right')
    ax[0].legend(fontsize=7)
    fig.suptitle('GRID, 29 training speakers: loss curves (Protocol A)', y=1.03)
    save(fig, out, 'fig02_loss_curves.png')


def fig_val_curves(out, cur):
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    for k, d in cur.items():
        ax[0].plot(d.epoch, 100 * d.val_wer, color=COL[k], label=NAME[k])
        ax[1].plot(d.epoch, 100 * d.val_cer, color=COL[k], label=NAME[k])
        ax[2].plot(d.epoch, 100 * d.val_sentence_accuracy, color=COL[k], label=NAME[k])
        b = d.loc[d.val_cer.idxmin()]
        ax[1].scatter([b.epoch], [100 * b.val_cer], color=COL[k], marker='*', s=70, zorder=5)
    ax[0].set_title('Validation WER, greedy (%)'); ax[1].set_title('Validation CER, greedy (%)'); ax[1].text(0.97, 0.9, '★ = selected epoch', transform=ax[1].transAxes, ha='right', fontsize=7); ax[2].set_title('Validation sentence accuracy (%)')
    ax[0].set_ylim(0, 60); ax[1].set_ylim(0, 25)
    for a in ax:
        a.set_xlabel('epoch')
    ax[0].legend(fontsize=7)
    fig.suptitle('GRID, 29 training speakers: validation curves on unseen speakers s20 and s22 (Protocol A)', y=1.03)
    save(fig, out, 'fig03_validation_curves.png')


def fig_protocols(out, cur):
    b = pd.read_csv(R('training_curves', 'grid_full_lipnetsplit.csv'))
    a = cur['full']
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    ax[0].plot(a.epoch, a.train_ctc_loss, color=COL['full'], label='Protocol A (unseen validation)')
    ax[0].plot(b.epoch, b.train_ctc_loss, color='#8e44ad', ls='--', label='Protocol B (seen-speaker validation)')
    ax[0].set_title('Training CTC loss'); ax[0].set_yscale('log')
    ax[1].plot(a.epoch, a.val_ctc_loss, color=COL['full']); ax[1].plot(b.epoch, b.val_ctc_loss, color='#8e44ad', ls='--')
    ax[1].set_title('Validation CTC loss'); ax[1].set_yscale('log')
    ax[2].plot(a.epoch, 100 * a.val_wer, color=COL['full']); ax[2].plot(b.epoch, 100 * b.val_wer, color='#8e44ad', ls='--')
    ax[2].set_title('Validation WER, greedy (%)')
    for x in ax:
        x.set_xlabel('epoch')
    ax[0].legend(fontsize=7)
    fig.suptitle('Full model: unseen-speaker validation (A) vs validation on seen speakers (B). Training curves agree; validation of B is optimistic', y=1.03, fontsize=9)
    save(fig, out, 'fig04_protocol_curves.png')


def fig_lrw_curves(out):
    f = pd.read_csv(R('training_curves', 'lrw_full.csv')); v = pd.read_csv(R('training_curves', 'lrw_visual_only.csv'))
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.2))
    for d, k in ((f, 'full'), (v, 'visual_only')):
        ax[0].plot(d.epoch, d.train_ctc_loss, color=COL[k], label=NAME[k])
        ax[1].plot(d.epoch, d.val_ctc_loss, color=COL[k])
        ax[2].plot(d.epoch, 100 * d.val_cer, color=COL[k])
        ax[3].plot(d.epoch, 100 * d.val_sentence_accuracy, color=COL[k])
    for a, t in zip(ax, ('Training CTC loss', 'Validation CTC loss', 'Validation CER, greedy (%)', 'Validation word accuracy, greedy (%)')):
        a.set_title(t); a.set_xlabel('epoch')
    ax[0].legend(fontsize=7)
    fig.suptitle('LRW (20% of training clips, 500 words): training and validation curves', y=1.04)
    save(fig, out, 'fig05_lrw_curves.png')


# ---------------------------------------------------------------- results figures
def fig_decomposition(out):
    models = (('visual_only', 'grid_visual_only'), ('visual_word', 'grid_visual_word'), ('static', 'grid_static'), ('full', None))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for j, (suffix, title) in enumerate((('evaluation_results.json', 'Clean'), ('evaluation_results_corrupt0.3.json', '30% of frames corrupted'))):
        for i, (k, folder) in enumerate(models):
            path = R('grid_full' if k == 'full' else folder, suffix)
            w, lo, hi = wer_ci(path)
            ax[j].bar(i, w, color=COL[k], yerr=[[w - lo], [hi - w]], capsize=3)
            ax[j].text(i, hi + 0.4, f'{w:.1f}', ha='center', fontsize=8)
        ax[j].set_xticks(range(4)); ax[j].set_xticklabels(['Visual-only', 'Visual +\nword loss*', 'Static\nfusion', 'Full'], fontsize=8)
        ax[j].set_title(title)
    ax[0].set_ylabel('WER (%), grammar-constrained')
    fig.suptitle('GRID, 29 speakers, test s1 and s2: where the gain over a visual-only model comes from', y=1.03)
    fig.text(0.5, -0.06, '* word-loss model was stopped early at epoch 8 (rerun pending). Error bars: 95% bootstrap over utterances (unpaired; paired differences are in Table 4).', ha='center', fontsize=7)
    save(fig, out, 'fig06_decomposition.png')


def fig_seeds(out):
    g = R('gate_ablation')
    W = lambda n: 100 * json.load(open(os.path.join(g, n)))['constrained']['wer']
    cfg = [('Gated multi-scale', 'multi', [18.8, W('ie_seed1_clean.json'), W('ie_seed2_clean.json')], [0]),
           ('Gated single-scale', 'single', [W('ss_seed42_clean.json'), W('ss_seed1_clean.json'), W('ss_seed2_clean.json')], []),
           ('Entropy gate', 'entropy', [19.5, W('entropy_seed1_clean.json'), W('entropy_seed2_clean.json')], [0]),
           ('Static fusion', 'static', [W('static_seed42_clean.json'), W('static_seed1_clean.json'), W('static_seed2_clean.json')], []),
           ('Intrinsic-only gate', 'ambiguity', [W('ambiguity_seed42_clean.json')], [])]
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    for i, (name, k, vals, hollow) in enumerate(cfg):
        x = np.full(len(vals), i) + np.linspace(-0.12, 0.12, len(vals))
        for j, (xx, v) in enumerate(zip(x, vals)):
            ax.scatter(xx, v, s=46, facecolor='white' if j in hollow else COL[k], edgecolor=COL[k], lw=1.4, zorder=3)
        if len(vals) > 1:
            m, s = np.mean(vals), np.std(vals, ddof=1)
            ax.errorbar(i + 0.3, m, yerr=s, fmt='_', color='k', capsize=4, lw=1.2)
            ax.text(i + 0.36, m, f'{m:.2f}\n±{s:.2f}', fontsize=6.8, va='center')
    ax.set_xticks(range(5)); ax.set_xticklabels([c[0] for c in cfg], fontsize=7.5, rotation=10)
    ax.set_ylabel('WER (%), 8 training speakers, test s1/s2'); ax.set_xlim(-0.5, 4.9)
    ax.set_title('Seed variation: each dot is one training run (seeds 42, 1, 2); bar = mean ± sd')
    ax.text(0.01, 0.02, 'hollow = seed-42 value taken from the original ablation table (result file not re-analysed)', transform=ax.transAxes, fontsize=6.5, color='#555555')
    save(fig, out, 'fig07_seed_ablation.png')


def fig_controls(out):
    def wer(path):
        return 100 * json.load(open(path))['constrained']['wer']
    names = [('Intrinsic-extrinsic\nseed 1', 'IE_seed1'), ('Intrinsic-extrinsic\nseed 2', 'IE_seed2'), ('Entropy\nseed 1', 'entropy_seed1'),
             ('Entropy\nseed 2', 'entropy_seed2'), ('29-speaker\nintrinsic-extrinsic', '29spk')]
    rows = []
    for label, key in names:
        base_dir = R('gate_control') if key == '29spk' else R(f'gate_control_{key}')
        fixed = wer(os.path.join(base_dir, 'mean-fixed_clean.json')) - wer(os.path.join(base_dir, 'gate_clean.json'))
        a = R(f'attn_control_{key}')
        frozen = wer(os.path.join(a, 'frozen-attn_clean.json')) - wer(os.path.join(a, 'gate_clean.json'))
        sh = R(f'shuffle_control_{key}')
        shuf = (wer(os.path.join(sh, 'shuffled-attn_clean.json')) - wer(os.path.join(sh, 'gate_clean.json'))) if os.path.exists(os.path.join(sh, 'shuffled-attn_clean.json')) else np.nan
        rows.append((label, fixed, frozen, shuf))
    fig, ax = plt.subplots(figsize=(9, 3.6))
    x = np.arange(len(rows)); w = 0.26
    ax.bar(x - w, [r[1] for r in rows], w, color='#16a085', label='gate weights fixed to constants')
    ax.bar(x, [r[2] for r in rows], w, color='#c0392b', label='scale attention frozen (mean)')
    ax.bar(x + w, [r[3] for r in rows], w, color='#e07b00', label="scale attention shuffled (another clip's)")
    for xi, r in zip(x, rows):
        if np.isnan(r[3]):
            ax.text(xi + w, 0.4, 'not run', ha='center', fontsize=6.5, rotation=90)
    for off, idx in ((-w, 1), (0, 2), (w, 3)):
        for xi, r in zip(x, rows):
            if not np.isnan(r[idx]):
                ax.text(xi + off, max(r[idx], 0) + 0.3, f'{r[idx]:+.2f}' if idx == 1 else f'{r[idx]:.1f}', ha='center', fontsize=6.5, rotation=90 if idx == 1 else 0)
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], fontsize=7.5)
    ax.set_ylabel('increase in WER vs trained model (points)'); ax.set_ylim(-0.5, 27)
    ax.set_title('Intervention controls (clean test, no retraining): gate weights do no work, the scale attention is relied on', fontsize=9)
    ax.legend(fontsize=7.5, loc='upper center', ncol=3)
    save(fig, out, 'fig08_controls.png')


def fig_protocolB(out):
    r = json.load(open(R('grid_lipnetsplit', 'evaluation_results.json')))
    rc = json.load(open(R('grid_lipnetsplit', 'evaluation_results_corrupt0.3.json')))
    from src.decoding import edit_distance
    def per(rj, col):
        d = {}
        for c in rj['clips']:
            sp = c[0].split('/')[0]
            e, n = d.get(sp, (0, 0))
            d[sp] = (e + edit_distance(c[1].split(), c[col].split()), n + len(c[1].split()))
        return {k: 100 * e / n for k, (e, n) in d.items()}
    clean, greedy, corr = per(r, 2), per(r, 3), per(rc, 2)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={'width_ratios': [1, 1.2]})
    sp = ['s1', 's2', 's20', 's22']; x = np.arange(4); w = 0.27
    ax[0].bar(x - w, [clean[s] for s in sp], w, color=COL['full'], label='clean, grammar')
    ax[0].bar(x, [greedy[s] for s in sp], w, color='#6f9bd8', label='clean, greedy')
    ax[0].bar(x + w, [corr[s] for s in sp], w, color='#9aa7b8', label='30% corrupted, grammar')
    ax[0].set_xticks(x); ax[0].set_xticklabels(sp); ax[0].set_ylabel('WER (%)'); ax[0].legend(fontsize=7)
    ax[0].set_title('Our full model, LipNet test speakers (Protocol B)')
    pub = [('LipNet (no LM)', 13.6), ('LipNet', 11.4), ('LCSNet', 11.6), ('Wu et al. 2024', 10.21), ('LipFormer', 9.64), ('SIFLip 2026', 6.23)]
    ours = [('Ours, greedy', 100 * r['greedy']['wer']), ('Ours, grammar', 100 * r['constrained']['wer'])]
    allv = pub + ours
    ax[1].barh(range(len(allv)), [v for _, v in allv], color=['#9aa7b8'] * len(pub) + [COL['full']] * 2)
    for i, (_, v) in enumerate(allv):
        ax[1].text(v + 0.2, i, f'{v:.2f}', va='center', fontsize=7.5)
    ax[1].set_yticks(range(len(allv))); ax[1].set_yticklabels([n for n, _ in allv], fontsize=8); ax[1].invert_yaxis(); ax[1].set_xlabel('WER (%)')
    ax[1].set_title('Published unseen-speaker GRID results (same four speakers)')
    ax[1].text(1.0, -0.2, 'published values as reported in the cited papers; SIFLip metric label to be verified; decoders differ', transform=ax[1].transAxes, ha='right', fontsize=6.5, color='#555555')
    save(fig, out, 'fig09_protocolB.png')


def fig_lrw_buckets(out):
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    edges = [('0', 0, 0), ('1-2', 1, 2), ('3-5', 3, 5), ('6+', 6, 10 ** 9)]
    for i, (k, path) in enumerate((('full', R('lrw_main_topk', 'evaluation_results_corrupt0.3.json')), ('visual_only', R('lrw_visual_only', 'evaluation_results_corrupt0.3.json')))):
        r = json.load(open(path))
        accs, los, his = [], [], []
        for _, lo, hi in edges:
            sel = [c for c in r['clips'] if lo <= c[4] <= hi]
            kk = sum(c[6] == 1 for c in sel); n = len(sel)
            l, h = wilson(kk, n)
            accs.append(100 * kk / n); los.append(100 * kk / n - 100 * l); his.append(100 * h - 100 * kk / n)
        xs = np.arange(4) + (i - 0.5) * 0.36
        ax.bar(xs, accs, 0.36, color=COL[k], yerr=[los, his], capsize=2, label=NAME[k])
    ax.set_xticks(range(4)); ax.set_xticklabels([e[0] for e in edges]); ax.set_xlabel('unreliable (masked) frames per clip, 30%-corrupted LRW test')
    ax.set_ylabel('top-1 word accuracy (%)'); ax.legend(fontsize=7.5)
    ax.set_title('LRW: accuracy falls with the number of unreliable frames')
    save(fig, out, 'fig10_lrw_buckets.png')


# ---------------------------------------------------------------- model-based figures
def cache_path(name):
    os.makedirs(R('figure_cache'), exist_ok=True)
    return R('figure_cache', name)


def compute_gate_cache(device='mps'):
    import torch
    from torch.utils.data import DataLoader
    from src.config import Config
    from src.data_loader import GRIDDataset, collate_fn
    from models.fusion_network import ModelFactory
    from scripts.diagnose_gate import collect
    specs = [('LRW full model', os.path.join(ROOT, 'checkpoints', 'best_model.pth'), 'lrw'),
             ('GRID 29-speaker model', os.path.join(ROOT, 'checkpoints', 'v2-29spk-ie-local', 'best_model.pth'), 'grid'),
             ('GRID 8-speaker, seed 2 (collapsed)', '/Users/dnallusa/dk4products/checkpoints/best_model_IE_seed2.pth', 'grid')]
    res = {}
    for name, ck, ds in specs:
        model = ModelFactory.load_pretrained_model(ck)
        model.to(torch.device(device)).eval()
        if ds == 'lrw':
            from src.lrw_data import LRWDataset
            Config.set_lrw_dir(os.path.join(ROOT, 'data', 'lrw_preprocessed'))
            data = LRWDataset(Config.LRW_PREPROCESSED_DIR, split='test', max_samples_per_subject=2)
        else:
            data = GRIDDataset(Config.DATA_DIR, subjects=['s1', 's2'], max_samples_per_subject=100)
        loader = DataLoader(data, batch_size=16, shuffle=False, num_workers=0, collate_fn=collate_fn)
        c = collect(model, loader, torch.device(device))
        w, att = c['w'], c['att']
        res[name] = {'w_scale': w.mean(0).tolist(), 'att_scale': att.mean(0).tolist(), 'plain_mean': float(w.mean()),
                     'effective': float((att * w).sum(1).mean()), 'w_std': w.std(0).tolist()}
        print(name, res[name])
        Config.set_dataset('grid') if ds == 'lrw' else None
    json.dump(res, open(cache_path('gate_summary.json'), 'w'), indent=1)
    return res


def fig_gate_weights(out):
    res = json.load(open(cache_path('gate_summary.json')))
    fig, ax = plt.subplots(1, len(res), figsize=(11, 3.3), sharey=True)
    for a, (name, d) in zip(np.atleast_1d(ax), res.items()):
        labels = ['scale 1', 'scale 3', 'scale 5', 'scale 7', 'plain mean\nover scales', 'effective\n(attention-weighted)']
        vals = d['w_scale'] + [d['plain_mean'], d['effective']]
        cols = ['#8fb3e0'] * 4 + ['#9aa7b8', '#c0392b']
        a.bar(range(6), vals, color=cols)
        for i, v in enumerate(vals):
            a.text(i, v + 0.02, f'{v:.2f}', ha='center', fontsize=7)
        a.set_xticks(range(6)); a.set_xticklabels(labels, fontsize=6.5, rotation=40, ha='right')
        a.set_title(name, fontsize=8.5); a.set_ylim(0, 1.12)
    np.atleast_1d(ax)[0].set_ylabel('mean language weight')
    fig.suptitle('Per-scale gate weights, their plain mean and the attention-weighted effective weight (clean test clips)', y=1.04)
    save(fig, out, 'fig11_gate_weights.png')


def compute_ambiguity_cache(device='mps'):
    import torch
    from torch.utils.data import DataLoader
    from src.config import Config
    from src.data_loader import GRIDDataset, collate_fn
    from src.metrics import batch_to_device
    from models.fusion_network import ModelFactory
    model = ModelFactory.load_pretrained_model(os.path.join(ROOT, 'checkpoints', 'v2-29spk-ie-local', 'best_model.pth'))
    dev = torch.device(device); model.to(dev).eval()
    ds = GRIDDataset(Config.DATA_DIR, subjects=['s1', 's2'])
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0, collate_fn=collate_fn)
    cols = {k: [] for k in ('alpha', 'true_amb', 'err', 'word')}
    with torch.no_grad():
        for batch in loader:
            d = batch_to_device(batch, dev)
            p = model(d['frames'], lengths=d['lengths'], speaker_ids=model.speaker_ids_for(batch['subjects'], dev), quality=d['quality'])
            pred = p['phoneme_logits'].argmax(-1).cpu()
            vis = batch['visemes']; ok = (vis >= 0) & batch['detected'] & (vis != 11)
            cols['alpha'].append(p['ambiguity_scores'].float().cpu()[ok].numpy()); cols['true_amb'].append(batch['ambiguity_scores'][ok].numpy())
            cols['err'].append((pred != batch['phonemes'])[ok].numpy()); cols['word'].append(batch['word_labels'][ok].numpy())
    np.savez(cache_path('ambiguity.npz'), **{k: np.concatenate(v) for k, v in cols.items()})


def fig_ambiguity(out):
    from src.config import Config
    from src.metrics import HOMOPHENE_GROUPS
    c = np.load(cache_path('ambiguity.npz'))
    alpha, tamb, err, word = c['alpha'], c['true_amb'], c['err'], c['word']
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
    hi = tamb > Config.AMBIGUITY_THRESHOLD
    bins = np.linspace(0.2, 1, 33)
    ax[0].hist(alpha[hi], bins=bins, alpha=0.7, color='#c0392b', label=f'true viseme ambiguous (a>0.7), n={hi.sum()}', density=True)
    ax[0].hist(alpha[~hi], bins=bins, alpha=0.7, color='#1f4e9c', label=f'true viseme not ambiguous, n={(~hi).sum()}', density=True)
    ax[0].set_xlabel(r'predicted ambiguity $\alpha_t$'); ax[0].set_ylabel('density'); ax[0].legend(fontsize=6.5)
    ax[0].set_title(r'(a) $\alpha_t$ tracks the true viseme class')
    edges = np.quantile(alpha, [1 / 3, 2 / 3]); terc = np.digitize(alpha, edges)
    rates = [100 * err[terc == i].mean() for i in range(3)]
    ax[1].bar(range(3), rates, color=['#6f9bd8', '#4a7cc2', '#1f4e9c'])
    for i, r in enumerate(rates):
        ax[1].text(i, r + 0.5, f'{r:.1f}%', ha='center', fontsize=8)
    ax[1].set_xticks(range(3)); ax[1].set_xticklabels(['low $\\alpha$', 'mid', 'high $\\alpha$']); ax[1].set_ylabel('frame-level phoneme error rate (%)')
    ax[1].set_title(r'(b) $\alpha_t$ does not predict errors'); ax[1].set_ylim(0, 40)
    vocab = Config.VOCABULARY
    homo = {l for g in HOMOPHENE_GROUPS for l in g}
    rows = []
    for wi in np.unique(word):
        if 0 <= wi < len(vocab) and (word == wi).sum() >= 50 and len(vocab[wi]) == 1:
            rows.append((vocab[wi], alpha[word == wi].mean()))
    rows.sort(key=lambda r: -r[1])
    ax[2].bar(range(len(rows)), [r[1] for r in rows], color=['#c0392b' if r[0] in homo else '#7a7a7a' for r in rows])
    ax[2].set_xticks(range(len(rows))); ax[2].set_xticklabels([r[0] for r in rows], fontsize=7); ax[2].set_ylim(0.4, 1.05)
    ax[2].set_ylabel(r'mean $\alpha_t$ over the letter frames')
    ax[2].set_title('(c) letters: homophene-group letters (red) vs others')
    save(fig, out, 'fig12_ambiguity.png')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default=os.path.join(ROOT, '..', 'Lipreading_Artifact', 'figures'))
    ap.add_argument('--with-models', action='store_true', help='rerun checkpoints for the gate-weight and ambiguity figures')
    ap.add_argument('--device', default='mps')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    cur = load_curves()
    fig_architecture(args.out_dir)
    fig_loss_curves(args.out_dir, cur); fig_val_curves(args.out_dir, cur); fig_protocols(args.out_dir, cur); fig_lrw_curves(args.out_dir)
    fig_decomposition(args.out_dir); fig_seeds(args.out_dir); fig_controls(args.out_dir); fig_protocolB(args.out_dir); fig_lrw_buckets(args.out_dir)
    if args.with_models:
        if not os.path.exists(cache_path('gate_summary.json')):
            compute_gate_cache(args.device)
        if not os.path.exists(cache_path('ambiguity.npz')):
            compute_ambiguity_cache(args.device)
    if os.path.exists(cache_path('gate_summary.json')):
        fig_gate_weights(args.out_dir)
    if os.path.exists(cache_path('ambiguity.npz')):
        fig_ambiguity(args.out_dir)


if __name__ == '__main__':
    main()
