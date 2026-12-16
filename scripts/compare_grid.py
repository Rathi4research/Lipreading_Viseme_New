"""Paired comparison of GRID evaluation runs (e.g. the full model vs a visual-only baseline).

Reads the per-utterance records that `run_evaluation` writes for GRID (`clips` in evaluation_results*.json /
test_results.json) and compares each run against the first one on the same utterances: WER/CER with a
paired bootstrap over utterances (resampling utterances, so correlated errors are accounted for) and sentence
accuracy with a McNemar test.

    python scripts/compare_grid.py \
        --run full=results/grid_full/evaluation_results.json \
        --run visual_only=results/grid_visual/evaluation_results.json \
        [--decode constrained|greedy] [--bootstrap 2000]
"""
import argparse
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from src.decoding import edit_distance


def load(path):
    with open(path) as f:
        r = json.load(f)
    if not r.get('clips'):
        sys.exit(f"{path} has no per-utterance 'clips' (re-run evaluation with the current code)")
    return r


def per_utt(run, decode):
    col = 2 if decode == 'constrained' else 3
    out = {}
    for c in run['clips']:
        ref, hyp = c[1], c[col]
        out[c[0]] = (edit_distance(ref.split(), hyp.split()), len(ref.split()),
                     edit_distance(list(ref), list(hyp)), len(ref), ref == hyp)
    return out


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    if n <= 1000:
        k = min(b, c)
        return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return math.erfc(math.sqrt((abs(b - c) - 1) ** 2 / n / 2))


def rate(items, idx_err, idx_n):
    return sum(x[idx_err] for x in items) / max(sum(x[idx_n] for x in items), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', action='append', required=True, metavar='LABEL=PATH')
    ap.add_argument('--decode', choices=('constrained', 'greedy'), default='constrained')
    ap.add_argument('--bootstrap', type=int, default=2000)
    args = ap.parse_args()
    runs = []
    for spec in args.run:
        label, _, path = spec.partition('=')
        runs.append((label, per_utt(load(path), args.decode)))
    ref_label, ref = runs[0]
    rng = random.Random(0)

    print(f"Decoding: {args.decode}. Differences are (run - {ref_label}); negative WER difference = run is better.")
    print("| run | utterances | WER | CER | sentence acc | WER diff vs ref [95% bootstrap CI] | CER diff | "
          "only ref right | only run right | McNemar p |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for label, data in runs:
        keys = [k for k in ref if k in data]
        a, b = [ref[k] for k in keys], [data[k] for k in keys]
        row = (f"| {label} | {len(keys)} | {100 * rate(b, 0, 1):.2f}% | {100 * rate(b, 2, 3):.2f}% | "
               f"{100 * sum(x[4] for x in b) / len(b):.2f}% |")
        if label == ref_label:
            print(row + " | | | | |")
            continue
        diffs, cdiffs = [], []
        for _ in range(args.bootstrap):
            idx = [rng.randrange(len(keys)) for _ in keys]
            ra, rb = [a[i] for i in idx], [b[i] for i in idx]
            diffs.append(rate(rb, 0, 1) - rate(ra, 0, 1))
            cdiffs.append(rate(rb, 2, 3) - rate(ra, 2, 3))
        diffs.sort(); cdiffs.sort()
        lo, hi = diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs)) - 1]
        d = rate(b, 0, 1) - rate(a, 0, 1)
        only_ref = sum(x[4] and not y[4] for x, y in zip(a, b))
        only_run = sum(y[4] and not x[4] for x, y in zip(a, b))
        print(row + f" {100 * d:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}] pts | "
              f"{100 * (rate(b, 2, 3) - rate(a, 2, 3)):+.2f} pts | {only_ref} | {only_run} | "
              f"{mcnemar_p(only_ref, only_run):.3g} |")


if __name__ == '__main__':
    main()
