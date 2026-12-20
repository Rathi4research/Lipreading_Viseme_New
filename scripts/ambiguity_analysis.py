"""Does the model's intrinsic ambiguity score find ambiguity?

alpha_t = sum_v p(v|x_t) a(v) is computed from the model's own viseme posterior (never from labels). This script checks, on
labelled GRID test clips, whether alpha_t
  1. tracks the ambiguity of the TRUE viseme at each speech frame (Pearson/Spearman correlation with a(v*)),
  2. predicts the model's own frame-level phoneme errors (AUROC, plus error rate by alpha tercile), and
  3. is higher on words that are visually ambiguous (letters in homophene groups, e.g. b/p) than on distinct ones
     (mean alpha over the frames of each word; per-word table).

    python scripts/ambiguity_analysis.py --checkpoint-path checkpoints/v2-29spk-ie-local/best_model.pth --test-subjects s1 s2
"""
import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from src.config import Config
from src.data_loader import GRIDDataset, collate_fn
from src.metrics import HOMOPHENE_GROUPS, batch_to_device
from models.fusion_network import ModelFactory


def auroc(score, positive):
    """AUROC of `score` for detecting `positive` (Mann-Whitney, ties averaged)."""
    from scipy.stats import rankdata
    positive = positive.astype(bool)
    n1, n0 = positive.sum(), (~positive).sum()
    if n1 == 0 or n0 == 0:
        return float('nan')
    r = rankdata(score)
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint-path', required=True)
    ap.add_argument('--data-dir', default=None)
    ap.add_argument('--test-subjects', nargs='+', default=['s1', 's2'])
    ap.add_argument('--max-samples', type=int, default=None)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()

    model = ModelFactory.load_pretrained_model(args.checkpoint_path)
    if args.data_dir:
        Config.set_data_dir(args.data_dir)
    device = torch.device(args.device)
    model.to(device).eval()
    ds = GRIDDataset(args.data_dir or Config.DATA_DIR, subjects=args.test_subjects, max_samples_per_subject=args.max_samples)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0, collate_fn=collate_fn)

    cols = {k: [] for k in ('alpha', 'true_amb', 'err', 'word', 'viseme')}
    with torch.no_grad():
        for batch in loader:
            d = batch_to_device(batch, device)
            sp = model.speaker_ids_for(batch['subjects'], device)
            p = model(d['frames'], lengths=d['lengths'], speaker_ids=sp, quality=d['quality'])
            alpha = p['ambiguity_scores'].float().cpu()                         # (B, T) from the model's own posterior
            ph_pred = p['phoneme_logits'].argmax(-1).cpu()
            vis, ph, wd = batch['visemes'], batch['phonemes'], batch['word_labels']
            ok = (vis >= 0) & batch['detected']                                  # real frames with a detected face
            speech = ok & (vis != 11)                                            # 11 = silence viseme
            cols['alpha'].append(alpha[speech].numpy())
            cols['true_amb'].append(batch['ambiguity_scores'][speech].numpy())
            cols['err'].append((ph_pred != ph)[speech].numpy())
            cols['word'].append(wd[speech].numpy())
            cols['viseme'].append(vis[speech].numpy())
    c = {k: np.concatenate(v) for k, v in cols.items()}
    n = len(c['alpha'])
    from scipy.stats import pearsonr, spearmanr
    print(f"speech frames: {n}")
    print(f"1. alpha vs ambiguity of the true viseme: Pearson {pearsonr(c['alpha'], c['true_amb'])[0]:.3f}, "
          f"Spearman {spearmanr(c['alpha'], c['true_amb'])[0]:.3f}")
    print(f"   mean alpha: frames whose true viseme is high-ambiguity (>{Config.AMBIGUITY_THRESHOLD}) "
          f"{c['alpha'][c['true_amb'] > Config.AMBIGUITY_THRESHOLD].mean():.3f} vs low {c['alpha'][c['true_amb'] <= Config.AMBIGUITY_THRESHOLD].mean():.3f}")
    print(f"2. predicting the model's own frame-level phoneme errors: AUROC(alpha) = {auroc(c['alpha'], c['err']):.3f}; "
          f"AUROC(true-viseme ambiguity, oracle) = {auroc(c['true_amb'], c['err']):.3f}; overall error rate {c['err'].mean():.3f}")
    hi = c['true_amb'] > Config.AMBIGUITY_THRESHOLD
    print(f"   speech frames only, phoneme accuracy for frames whose TRUE viseme is high-ambiguity: {1 - c['err'][hi].mean():.3f} "
          f"(n={int(hi.sum())}) vs low-ambiguity: {1 - c['err'][~hi].mean():.3f} (n={int((~hi).sum())})  "
          f"[silence frames, which count as low-ambiguity and are easy, are excluded here]")
    edges = np.quantile(c['alpha'], [1 / 3, 2 / 3])
    terc = np.digitize(c['alpha'], edges)
    print("   phoneme error rate by alpha tercile (low / mid / high): "
          + " / ".join(f"{c['err'][terc == i].mean():.3f} (n={int((terc == i).sum())})" for i in range(3)))

    vocab = Config.VOCABULARY
    group_of = {}
    for g in HOMOPHENE_GROUPS:
        for letter in g:
            group_of[letter] = tuple(g)
    rows = []
    for wi in np.unique(c['word']):
        if 0 <= wi < len(vocab):
            m = c['word'] == wi
            if m.sum() >= 50:
                rows.append((vocab[wi], float(c['alpha'][m].mean()), float(c['true_amb'][m].mean()), int(m.sum())))
    rows.sort(key=lambda r: -r[1])
    letters = [r for r in rows if len(r[0]) == 1 and r[0].isalpha()]
    hom = [r[1] for r in letters if r[0] in group_of]
    dis = [r[1] for r in letters if r[0] not in group_of]
    print(f"3. mean alpha over the frames of each letter word: homophene-group letters {np.mean(hom):.3f} (n={len(hom)}) "
          f"vs distinct letters {np.mean(dis):.3f} (n={len(dis)})")
    ranked = [r[0] for r in rows]
    print("   words ranked by mean alpha (most ambiguous first), top 12:", ", ".join(f"{r[0]} {r[1]:.2f}" for r in rows[:12]))
    print("   bottom 8:", ", ".join(f"{r[0]} {r[1]:.2f}" for r in rows[-8:]))
    sp = spearmanr([r[1] for r in rows], [r[2] for r in rows])[0]
    print(f"   per-word mean alpha vs per-word mean true-viseme ambiguity: Spearman {sp:.3f} over {len(rows)} words")


if __name__ == '__main__':
    main()
