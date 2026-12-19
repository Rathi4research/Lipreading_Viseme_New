"""Fixed-weight control for the fusion gate: does the per-frame gate matter at all?

Evaluates one checkpoint (model_type=full) on the same utterances in several modes:
  gate        the trained per-frame gate (normal evaluation)
  mean-fixed  every frame uses its temporal scale's mean gate weight, measured on the clean evaluation set
  all-visual  language weight 0 everywhere
  all-lang    language weight 1 everywhere
  frozen-attn the gate stays live but the scale attention (which mixes the four temporal scales) is replaced by its mean
  shuffled-attn each clip gets the scale attention computed for another clip of its batch (same marginal distribution, no
              link to its own input): separates "uses input-dependent attention" from "any change to the attention hurts"
  all-fixed   both the gate weights and the scale attention replaced by their means (a fully input-independent mixture)
No training is involved. If `mean-fixed` scores the same as `gate` (a paired test, see below), the gate's frame-by-frame
adaptation is not what produces the model's accuracy; the all-visual / all-lang rows show how much the language
features matter at all. Results are written as evaluation JSONs (with per-utterance records) so that
scripts/compare_grid.py can be used on any pair of them.

    python scripts/gate_control.py --checkpoint-path checkpoints/v2-29spk-ie-local/best_model.pth \
        --test-subjects s1 s2 --out-dir results/gate_control [--corrupt-ratio 0.3]
"""
import argparse
import json
import os
import subprocess
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from src.config import Config
from src.data_loader import GRIDDataset, collate_fn
from src.metrics import run_evaluation
from models.fusion_network import ModelFactory
from torch.utils.data import DataLoader


def make_loader(args, corrupt_ratio):
    if Config.DATASET == 'lrw':
        from src.lrw_data import LRWDataset
        Config.set_lrw_dir(args.lrw_dir)
        ds = LRWDataset(Config.LRW_PREPROCESSED_DIR, split='test', max_samples_per_subject=args.max_samples,
                        corrupt_ratio=corrupt_ratio)
    else:
        ds = GRIDDataset(args.data_dir or Config.DATA_DIR, subjects=args.test_subjects,
                         max_samples_per_subject=args.max_samples, corrupt_ratio=corrupt_ratio)
    return DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)


def measure_scale_means(model, loader, device):
    """Mean language weight and mean scale-attention weight of each temporal scale over all valid frames of the
    loader. Returns (gate_means, attention_means), lists with one value per scale."""
    sums, att_sums, n = None, None, 0
    model.eval()
    with torch.no_grad():
        for batch in loader:
            frames = batch['frames'].to(device)
            sp = model.speaker_ids_for(batch['subjects'], device)
            p = model(frames, lengths=batch['lengths'].to(device), speaker_ids=sp, quality=batch['quality'].to(device))
            w = torch.stack([f[..., 1] for f in p['fusion_weights']], dim=-1).float().cpu()   # B, T, S
            valid = torch.arange(w.shape[1]).unsqueeze(0) < batch['lengths'].unsqueeze(1)
            a = p['scale_attention'].squeeze(-1).float().cpu()                                 # B, T, S
            s, sa = w[valid].sum(0), a[valid].sum(0)
            sums = s if sums is None else sums + s
            att_sums = sa if att_sums is None else att_sums + sa
            n += int(valid.sum())
    return (sums / n).tolist(), (att_sums / n).tolist()


def set_fixed(model, weights, attention=None):
    for m, w in zip(model.adaptive_fusion.fusion_modules, weights):
        m.fixed_weight = w
    model.adaptive_fusion.fixed_attention = attention


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint-path', required=True)
    ap.add_argument('--out-dir', default='results/gate_control')
    ap.add_argument('--data-dir', default=None)
    ap.add_argument('--test-subjects', nargs='+', default=['s1', 's2'])
    ap.add_argument('--lrw-dir', default=None)
    ap.add_argument('--max-samples', type=int, default=None, help='cap per speaker (GRID) / per word (LRW)')
    ap.add_argument('--corrupt-ratio', type=float, nargs='*', default=[0.0, 0.3])
    ap.add_argument('--modes', nargs='+', default=['gate', 'mean-fixed', 'all-visual', 'all-lang'],
                    choices=['gate', 'mean-fixed', 'all-visual', 'all-lang', 'frozen-attn', 'all-fixed', 'shuffled-attn'],
                    help="which evaluations to run ('gate' = the trained gate, used as the reference)")
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()

    model = ModelFactory.load_pretrained_model(args.checkpoint_path)
    if args.data_dir:
        Config.set_data_dir(args.data_dir)
    if model.model_type != 'full':
        sys.exit("needs a model_type=full checkpoint")
    device = torch.device(args.device)
    model.to(device)
    os.makedirs(args.out_dir, exist_ok=True)
    amp = Config.AMP and str(device).startswith('cuda')

    means, att_means = measure_scale_means(model, make_loader(args, 0.0), device)
    print(f"per-scale mean language weight on the clean set (scales {model.adaptive_fusion.scales}): "
          + ", ".join(f"{m:.3f}" for m in means))
    print("per-scale mean scale-attention weight: " + ", ".join(f"{m:.3f}" for m in att_means))
    # name -> (per-scale gate weights or None for the live gate, scale-attention weights or None for the live attention)
    all_modes = {'gate': (None, None), 'mean-fixed': (means, None), 'all-visual': ([0.0] * len(means), None),
                 'all-lang': ([1.0] * len(means), None), 'frozen-attn': (None, att_means),
                 'all-fixed': (means, att_means), 'shuffled-attn': (None, 'shuffle')}
    modes = {k: v for k, v in all_modes.items() if k in args.modes}
    written = {}
    for ratio in args.corrupt_ratio:
        loader = make_loader(args, ratio)
        tag = 'clean' if not ratio else f'corrupt{ratio:g}'
        for name, (weights, attn) in modes.items():
            set_fixed(model, [None] * len(means) if weights is None else weights, attn)
            r = run_evaluation(model, loader, device, full=True, amp=amp)
            r = {k: v for k, v in r.items() if not k.startswith('_')}
            path = os.path.join(args.out_dir, f'{name}_{tag}.json')
            with open(path, 'w') as f:
                json.dump(r, f, default=float)
            written[(name, tag)] = path
            c = r['constrained']
            head = (f"top-1 {r['word_topk']['top1']:.4f}" if r.get('word_topk') else
                    f"WER {c['wer']:.4f} CER {c['cer']:.4f} sentence acc {c['sentence_accuracy']:.4f}")
            print(f"[{tag:11s}] {name:11s} {head}", flush=True)
        set_fixed(model, [None] * len(means), None)
    print("\nPaired comparisons against the trained gate (GRID):")
    if Config.DATASET != 'lrw':
        here = os.path.dirname(os.path.abspath(__file__))
        for ratio in args.corrupt_ratio:
            tag = 'clean' if not ratio else f'corrupt{ratio:g}'
            print(f"\n-- {tag}")
            cmd = [sys.executable, os.path.join(here, 'compare_grid.py'), '--bootstrap', '1000']
            for name in modes:
                cmd += ['--run', f'{name}={written[(name, tag)]}']
            subprocess.run(cmd, check=False)


if __name__ == '__main__':
    main()
