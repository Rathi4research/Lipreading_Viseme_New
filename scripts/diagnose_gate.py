"""Per-scale diagnostics of the fusion gate (why does the mean language weight not move with reliability?).

For each of the four temporal scales of MultiScaleAdaptiveFusion this reports the gate's language weight and its
logit (intrinsic + extrinsic channels) on clean and corrupted test clips, split by frame type, plus how much of the
variation comes from the frame, the clip and the scale. The evaluation JSONs only keep the average over scales,
which hides a gate whose scales are individually saturated in different directions.

    python scripts/diagnose_gate.py --checkpoint-path checkpoints/best_model.pth --lrw-dir data/lrw_preprocessed \
        --clips-per-word 2 --corrupt-ratio 0.3
"""
import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from src.config import Config
from src.metrics import batch_to_device
from models.fusion_network import ModelFactory


def collect(model, loader, device):
    """Run the model; return per-frame arrays (N frames) of per-scale language weight/logits and frame labels."""
    fusion = model.adaptive_fusion
    captured = {}
    hooks = []
    for i, m in enumerate(fusion.fusion_modules):
        hooks.append(m.intrinsic_net.register_forward_hook(lambda mod, inp, out, i=i: captured.__setitem__(('int', i), out)))
        hooks.append(m.extrinsic_net.register_forward_hook(lambda mod, inp, out, i=i: captured.__setitem__(('ext', i), out)))
    rows = {k: [] for k in ('w', 'li', 'le', 'amb', 'unrel', 'clip', 'pos', 'quality', 'entropy', 'att')}
    clip_id = 0
    model.eval()
    with torch.no_grad():
        for batch in loader:
            d = batch_to_device(batch, device)
            sp = model.speaker_ids_for(batch['subjects'], device)
            p = model(d['frames'], lengths=d['lengths'], speaker_ids=sp, quality=d['quality'])
            B, T = d['frames'].shape[:2]
            S = len(fusion.scales)
            w = torch.stack([f[..., 1] for f in p['fusion_weights']], dim=-1).float().cpu()          # B, T, S
            li = torch.stack([captured[('int', i)].squeeze(-1) for i in range(S)], dim=-1).float().cpu()
            le = torch.stack([captured[('ext', i)].squeeze(-1) for i in range(S)], dim=-1).float().cpu()
            att = p['scale_attention'].squeeze(-1).float().cpu()                                      # B, T, S
            valid = torch.arange(T).unsqueeze(0) < batch['lengths'].unsqueeze(1)
            amb = (batch['ambiguity_scores'] > Config.AMBIGUITY_THRESHOLD)
            unrel = batch['quality'][..., 0] > 0
            for b in range(B):
                m = valid[b]
                n = int(m.sum())
                rows['w'].append(w[b][m].numpy()); rows['li'].append(li[b][m].numpy()); rows['le'].append(le[b][m].numpy())
                rows['amb'].append(amb[b][m].numpy()); rows['unrel'].append(unrel[b][m].numpy())
                rows['clip'].append(np.full(n, clip_id)); rows['pos'].append(np.arange(T)[m.numpy()])
                rows['quality'].append(batch['quality'][b][m].numpy()); rows['att'].append(att[b][m].numpy())
                rows['entropy'].append(p['entropy'][b][m].float().cpu().numpy())
                clip_id += 1
    for h in hooks:
        h.remove()
    return {k: np.concatenate(v) for k, v in rows.items()}


def report(name, r, scales):
    w, li, le = r['w'], r['li'], r['le']
    print(f"\n=== {name}: {len(w)} frames, {len(np.unique(r['clip']))} clips ===")
    print("per-scale language weight (mean | std over frames | share of frames with w<0.05 or w>0.95):")
    for i, s in enumerate(scales):
        sat = ((w[:, i] < 0.05) | (w[:, i] > 0.95)).mean()
        print(f"  scale {s}: mean {w[:, i].mean():.3f} | std {w[:, i].std():.3f} | saturated {100 * sat:.1f}% | "
              f"logit mean {(li[:, i] + le[:, i]).mean():+.2f} std {(li[:, i] + le[:, i]).std():.2f} "
              f"(intrinsic {li[:, i].mean():+.2f}±{li[:, i].std():.2f}, extrinsic {le[:, i].mean():+.2f}±{le[:, i].std():.2f})")
    avg = w.mean(1)
    print(f"averaged over scales: mean {avg.mean():.4f} | std over frames {avg.std():.4f}")
    # how much does the weight depend on the frame's position in the clip vs on anything else?
    pos_means = np.array([avg[r['pos'] == t].mean() for t in np.unique(r['pos'])])
    print(f"mean weight by frame position (min {pos_means.min():.3f}, max {pos_means.max():.3f}); "
          f"variance share explained by position: {1 - np.mean([(avg[r['pos'] == t] - avg[r['pos'] == t].mean()).var() * (r['pos'] == t).sum() for t in np.unique(r['pos'])]) * len(np.unique(r['pos'])) / max(avg.var() * len(avg), 1e-12):.2%}")
    for label, mask in (('reliable', ~r['unrel']), ('unreliable', r['unrel']), ('clear', ~r['amb']), ('ambiguous', r['amb'])):
        if mask.sum():
            print(f"  {label:11s} frames {int(mask.sum()):7d}: per-scale w "
                  + " ".join(f"{w[mask, i].mean():.3f}" for i in range(len(scales)))
                  + f" | avg {avg[mask].mean():.3f}")
    att = r['att']
    print("scale attention (how the four scales' outputs are mixed), mean per scale:")
    for label, mask in (('reliable', ~r['unrel']), ('unreliable', r['unrel']), ('clear', ~r['amb']), ('ambiguous', r['amb'])):
        if mask.sum():
            print(f"  {label:11s} " + " ".join(f"{att[mask, i].mean():.3f}" for i in range(len(scales)))
                  + f" | effective language weight (attention-weighted) {(att[mask] * w[mask]).sum(1).mean():.3f}")
    # sensitivity: correlation of the averaged weight with each input signal
    for k in ('amb', 'unrel', 'entropy'):
        x = r[k].astype(float)
        if x.std() > 0 and avg.std() > 0:
            print(f"  corr(avg weight, {k}) = {np.corrcoef(avg, x)[0, 1]:+.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint-path', required=True)
    ap.add_argument('--lrw-dir', default=None, help='LRW preprocessed dir (LRW checkpoints)')
    ap.add_argument('--data-dir', default=None, help='GRID data dir (GRID checkpoints; default Config.DATA_DIR)')
    ap.add_argument('--test-subjects', nargs='+', default=['s1'], help='GRID speakers')
    ap.add_argument('--clips-per-word', type=int, default=2, help='LRW clips per word / GRID clips per speaker')
    ap.add_argument('--corrupt-ratio', type=float, default=0.3)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()

    model = ModelFactory.load_pretrained_model(args.checkpoint_path)
    if args.data_dir:
        Config.set_data_dir(args.data_dir)
    if model.model_type != 'full':
        sys.exit("this diagnostic needs a model_type=full checkpoint")
    device = torch.device(args.device)
    model.to(device)
    from src.data_loader import GRIDDataset, collate_fn
    scales = model.adaptive_fusion.scales
    if Config.DATASET == 'lrw':
        if not args.lrw_dir:
            sys.exit("--lrw-dir is required for an LRW checkpoint")
        Config.set_lrw_dir(args.lrw_dir)
        from src.lrw_data import LRWDataset
    for name, ratio in (('clean', 0.0), (f'corrupted {args.corrupt_ratio:g}', args.corrupt_ratio)):
        if Config.DATASET == 'lrw':
            ds = LRWDataset(Config.LRW_PREPROCESSED_DIR, split='test', max_samples_per_subject=args.clips_per_word,
                            corrupt_ratio=ratio)
        else:
            ds = GRIDDataset(args.data_dir or Config.DATA_DIR, subjects=args.test_subjects,
                             max_samples_per_subject=args.clips_per_word, corrupt_ratio=ratio)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)
        report(name, collect(model, loader, device), scales)


if __name__ == '__main__':
    main()
