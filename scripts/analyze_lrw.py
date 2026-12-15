"""Turn LRW evaluation JSONs into paper-ready tables and figures.

Inputs are the `test_results.json` written at the end of training or the `evaluation_results.json` written
by `main.py evaluate` (also with --corrupt-ratio). The per-clip analyses (unreliable-frame buckets, per-word
and confusion tables, paired significance tests) need the `clips` list that `run_evaluation` writes for LRW;
JSONs from before that was added still get the headline and homophene tables.

    python scripts/analyze_lrw.py \
        --run clean=results/lrw_clean/evaluation_results.json \
        --run corrupt30=results/lrw_corrupt30/evaluation_results.json \
        --run visual_only=results/lrw_visual/evaluation_results.json \
        --out-dir results/lrw_analysis

The first --run is the main run: the per-word / confusion tables use it and the paired tests compare every
other run against it. Writes <out-dir>/lrw_results.md plus lrw_unreliable_buckets.png and lrw_homophene.png.
"""
import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

BUCKETS = [('0', 0, 0), ('1-2', 1, 2), ('3-5', 3, 5), ('6+', 6, 10 ** 9)]
GATE_ORDER = ('clear_reliable', 'ambiguous_reliable', 'clear_unreliable', 'ambiguous_unreliable')


# --------------------------------------------------------------------------- statistics
def wilson(k, n, z=1.96):
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return float('nan'), float('nan')
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_p(b, c):
    """Two-sided McNemar p-value from the discordant counts (b: only A right, c: only B right)."""
    n = b + c
    if n == 0:
        return 1.0
    if n <= 1000:  # exact binomial
        k = min(b, c)
        tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
        return min(1.0, 2 * tail)
    chi2 = (abs(b - c) - 1) ** 2 / n  # continuity-corrected chi-square, 1 dof
    return math.erfc(math.sqrt(chi2 / 2))


def fmt_p(p):
    return '<1e-6' if p < 1e-6 else f"{p:.3g}"


def pct(x, digits=2):
    return 'n/a' if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{digits}f}%"


def acc_ci(k, n):
    lo, hi = wilson(k, n)
    return f"{pct(k / n if n else float('nan'))} [{pct(lo)}, {pct(hi)}]"


# --------------------------------------------------------------------------- loading
def load_run(label, path):
    with open(path) as f:
        r = json.load(f)
    r['_label'], r['_path'] = label, path
    clips = r.get('clips')
    r['_clips'] = None
    if clips:
        r['_clips'] = [dict(utt=c[0], ref=c[1], hyp=c[2], greedy=c[3], unreliable=c[4], lang_w=c[5],
                            rank=c[6] if len(c) > 6 else None) for c in clips]
    return r


def word_accuracy(run):
    """(correct, total) for the lexicon-constrained top-1 word."""
    if run['_clips'] is not None:
        return sum(c['ref'] == c['hyp'] for c in run['_clips']), len(run['_clips'])
    return None, None  # JSON without per-clip records: only the rate is known


# --------------------------------------------------------------------------- sections
def topk_counts(run, k):
    """(hits, total) for the reference word being among the k best by CTC likelihood, or (None, None)."""
    clips = run['_clips']
    if clips is None or any(c['rank'] is None for c in clips):
        return None, None
    return sum(c['rank'] <= k for c in clips), len(clips)


def main_table(runs):
    lines = ["Top-1 / top-5 rank all 500 words by CTC likelihood (the usual LRW protocol); 'lexicon decode' is the "
             "single best alignment restricted to the lexicon (what the earlier tables used).", "",
             "| run | clips | top-1 (95% CI) | top-5 (95% CI) | lexicon decode | greedy | CER (greedy) | "
             "homophene words | distinct words | within-group confusion | epoch |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        k, n = word_accuracy(r)
        wh = r.get('word_homophene') or {}
        k1, n1 = topk_counts(r, 1)
        k5, n5 = topk_counts(r, 5)
        lines.append(
            f"| {r['_label']} | {n if n else 'n/a'} | "
            f"{acc_ci(k1, n1) if n1 else 'n/a'} | {acc_ci(k5, n5) if n5 else 'n/a'} | "
            f"{acc_ci(k, n) if n else pct(r['constrained']['sentence_accuracy'])} | "
            f"{pct(r['greedy']['sentence_accuracy'])} | {pct(r['greedy']['cer'])} | "
            f"{pct(wh.get('homophene_word_accuracy'))} (n={wh.get('homophene_words', 'n/a')}) | "
            f"{pct(wh.get('distinct_word_accuracy'))} | {pct(wh.get('within_group_confusion_rate'))} | "
            f"{r.get('epoch', 'n/a')} |")
    return lines


def homophene_reference(main):
    """Expected accuracy of guessing uniformly within the viseme-equivalent group (lip-only ceiling)."""
    from src.lrw_vocab import homophene_groups
    groups = homophene_groups()
    size = {w: len(g) for g in groups for w in g}
    if main['_clips'] is None:
        return groups, None
    refs = [c['ref'] for c in main['_clips'] if c['ref'] in size]
    if not refs:
        return groups, None
    return groups, sum(1 / size[w] for w in refs) / len(refs)


def homophene_section(runs, main):
    groups, ceiling = homophene_reference(main)
    wh = main.get('word_homophene') or {}
    out = [f"{len(groups)} homophene groups covering {sum(len(g) for g in groups)} of the 500 words "
           f"(words whose phoneme sequences map to an identical viseme sequence)."]
    if wh:
        out.append(f"Main run: homophene words {pct(wh['homophene_word_accuracy'])} vs distinct words "
                   f"{pct(wh['distinct_word_accuracy'])}; when a homophene word was wrong, the prediction was "
                   f"its own group-mate in {pct(wh['within_group_confusion_rate'])} of all homophene clips.")
    if ceiling is not None:
        out.append(f"Reference: a lip-only decoder that identifies the group perfectly and then guesses uniformly "
                   f"inside it scores {pct(ceiling)} on these words. Accuracy above that figure means the model "
                   f"uses cues beyond mouth shape (word duration, context features); well below it means errors "
                   f"are not just homophene ambiguity.")
    return out


def bucket_of(n):
    for name, lo, hi in BUCKETS:
        if lo <= n <= hi:
            return name


def unreliable_section(runs):
    have = [r for r in runs if r['_clips'] is not None]
    if not have:
        return ["No per-clip records in these JSONs; re-run `main.py evaluate` with the current code."]
    lines = ["Clips grouped by how many of their frames were unreliable (missed face detection, or time-masked in "
             "the corrupted evaluation). 'mean lang. weight' is the fusion gate's average weight on the language "
             "model for those clips.", "",
             "| run | unreliable frames | clips | word acc (95% CI) | mean lang. weight |", "|---|---|---|---|---|"]
    for r in have:
        by = defaultdict(lambda: [0, 0, 0.0, 0])  # correct, n, lang sum, lang n
        for c in r['_clips']:
            b = by[bucket_of(c['unreliable'])]
            b[0] += c['ref'] == c['hyp']
            b[1] += 1
            if c['lang_w'] is not None:
                b[2] += c['lang_w']
                b[3] += 1
        for name, _, _ in BUCKETS:
            k, n, ls, ln = by[name]
            if n:
                lines.append(f"| {r['_label']} | {name} | {n} | {acc_ci(k, n)} | "
                             f"{ls / ln:.3f} |" if ln else f"| {r['_label']} | {name} | {n} | {acc_ci(k, n)} | n/a |")
    return lines


def gate_section(runs):
    lines = ["Frame-level mean language weight by frame type (ambiguous = viseme shared by several phonemes; "
             "unreliable = missed detection / masked). 'avg' is the plain mean of the four temporal scales' gate "
             "weights; 'eff' weights each scale by the learned scale attention (what the model actually applies; "
             "only in JSONs written by the current code).", "",
             "| run | " + " | ".join(GATE_ORDER) + " |", "|---|" + "---|" * len(GATE_ORDER)]
    any_row = False
    for r in runs:
        g = r.get('gate')
        if not g:
            continue
        any_row = True

        def cell(k):
            if k not in g:
                return 'n/a'
            eff = g[k].get('mean_effective_language_weight')
            return (f"avg {g[k]['mean_language_weight']:.3f}" + (f" / eff {eff:.3f}" if eff is not None else '')
                    + f" (n={g[k]['frames']})")
        lines.append(f"| {r['_label']} | " + " | ".join(cell(k) for k in GATE_ORDER) + " |")
    return lines if any_row else ["No gate analysis in these JSONs."]


def paired_section(runs):
    main = runs[0]
    if main['_clips'] is None or len(runs) < 2:
        return ["Needs per-clip records in at least two runs."]
    base = {c['utt']: c['ref'] == c['hyp'] for c in main['_clips']}
    ref = main['_label']
    lines = [f"Paired comparison against **{ref}** on clips present in both runs (McNemar test on discordant clips).",
             "", f"| run | paired clips | acc (this run) | acc ({ref}) | difference | only {ref} right | "
             "only this run right | p |", "|---|---|---|---|---|---|---|---|"]
    for r in runs[1:]:
        if r['_clips'] is None:
            continue
        other = {c['utt']: c['ref'] == c['hyp'] for c in r['_clips']}
        common = [u for u in base if u in other]
        if not common:
            continue
        a = sum(base[u] for u in common)
        o = sum(other[u] for u in common)
        b = sum(base[u] and not other[u] for u in common)
        c = sum(other[u] and not base[u] for u in common)
        n = len(common)
        lines.append(f"| {r['_label']} | {n} | {pct(o / n)} | {pct(a / n)} | {100 * (o - a) / n:+.2f} pts | "
                     f"{b} | {c} | {fmt_p(mcnemar_p(b, c))} |")
    ranked = [r for r in runs[1:] if r['_clips'] is not None and all(c['rank'] is not None for c in r['_clips'])]
    if ranked and all(c['rank'] is not None for c in main['_clips']):
        for k in (1, 5):
            base_k = {c['utt']: c['rank'] <= k for c in main['_clips']}
            lines += ["", f"Paired top-{k} (CTC-likelihood ranking) against **{ref}**:", "",
                      f"| run | paired clips | top-{k} (this run) | top-{k} ({ref}) | difference | p |", "|---|---|---|---|---|---|"]
            for r in ranked:
                other = {c['utt']: c['rank'] <= k for c in r['_clips']}
                common = [u for u in base_k if u in other]
                a, o = sum(base_k[u] for u in common), sum(other[u] for u in common)
                b = sum(base_k[u] and not other[u] for u in common)
                c = sum(other[u] and not base_k[u] for u in common)
                n = len(common)
                lines.append(f"| {r['_label']} | {n} | {pct(o / n)} | {pct(a / n)} | {100 * (o - a) / n:+.2f} pts | "
                             f"{fmt_p(mcnemar_p(b, c))} |")
    return lines


def word_section(main, k=10):
    if main['_clips'] is None:
        return ["No per-clip records."]
    per = defaultdict(lambda: [0, 0])
    for c in main['_clips']:
        per[c['ref']][0] += c['ref'] == c['hyp']
        per[c['ref']][1] += 1
    ranked = sorted(per.items(), key=lambda kv: (kv[1][0] / kv[1][1], kv[0]))
    fmt = lambda items: ", ".join(f"{w} ({pct(v[0] / v[1], 0)})" for w, v in items)
    accs = sorted(v[0] / v[1] for v in per.values())
    lines = [f"Per-word accuracy over {len(per)} words: median {pct(accs[len(accs) // 2])}, "
             f"min {pct(accs[0])}, max {pct(accs[-1])}.", "",
             f"- Hardest {k}: {fmt(ranked[:k])}", f"- Easiest {k}: {fmt(ranked[::-1][:k])}", ""]
    from src.lrw_vocab import homophene_groups
    group_of = {w: i for i, g in enumerate(homophene_groups()) for w in g}
    conf = Counter((c['ref'], c['hyp']) for c in main['_clips'] if c['ref'] != c['hyp'])
    lines += ["Most frequent confusions (reference -> predicted); 'same group' = identical viseme sequence, i.e. "
              "unresolvable from the lips alone:", "", "| reference | predicted | count | same homophene group |",
              "|---|---|---|---|"]
    for (ref, hyp), n in conf.most_common(15):
        same = ref in group_of and group_of.get(ref) == group_of.get(hyp)
        lines.append(f"| {ref} | {hyp or '(none)'} | {n} | {'yes' if same else 'no'} |")
    total_err = sum(conf.values())
    in_group = sum(n for (ref, hyp), n in conf.items() if ref in group_of and group_of.get(ref) == group_of.get(hyp))
    lines += ["", f"{in_group} of {total_err} errors ({pct(in_group / total_err if total_err else float('nan'))}) "
              f"are confusions inside a homophene group."]
    return lines


# --------------------------------------------------------------------------- figures
def make_figures(runs, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    written = []
    have = [r for r in runs if r['_clips'] is not None]
    if have:
        fig, ax = plt.subplots(figsize=(7, 4))
        width = 0.8 / len(have)
        for i, r in enumerate(have):
            accs, errs = [], []
            for name, _, _ in BUCKETS:
                sel = [c for c in r['_clips'] if bucket_of(c['unreliable']) == name]
                k, n = sum(c['ref'] == c['hyp'] for c in sel), len(sel)
                lo, hi = wilson(k, n) if n else (0, 0)
                accs.append(100 * k / n if n else 0)
                errs.append([max(0.0, 100 * (k / n - lo)) if n else 0, max(0.0, 100 * (hi - k / n)) if n else 0])
            xs = [j + i * width for j in range(len(BUCKETS))]
            ax.bar(xs, accs, width, label=r['_label'], yerr=list(zip(*errs)), capsize=2)
        ax.set_xticks([j + 0.4 - width / 2 for j in range(len(BUCKETS))])
        ax.set_xticklabels([b[0] for b in BUCKETS])
        ax.set_xlabel('unreliable frames per clip')
        ax.set_ylabel('word accuracy (%)')
        ax.set_title('LRW word accuracy vs frame reliability')
        ax.legend()
        fig.tight_layout()
        path = os.path.join(out_dir, 'lrw_unreliable_buckets.png')
        fig.savefig(path, dpi=200)
        plt.close(fig)
        written.append(path)
    with_h = [r for r in runs if r.get('word_homophene')]
    if with_h:
        fig, ax = plt.subplots(figsize=(6, 4))
        width = 0.8 / len(with_h)
        for i, r in enumerate(with_h):
            wh = r['word_homophene']
            ax.bar([j + i * width for j in range(2)],
                   [100 * wh['distinct_word_accuracy'], 100 * wh['homophene_word_accuracy']], width, label=r['_label'])
        ax.set_xticks([0.4 - width / 2, 1.4 - width / 2])
        ax.set_xticklabels(['distinct words', 'homophene words'])
        ax.set_ylabel('word accuracy (%)')
        ax.set_title('LRW: homophene vs distinct words')
        ax.legend()
        fig.tight_layout()
        path = os.path.join(out_dir, 'lrw_homophene.png')
        fig.savefig(path, dpi=200)
        plt.close(fig)
        written.append(path)
    return written


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', action='append', required=True, metavar='LABEL=PATH',
                    help='evaluation JSON; repeat for each run (first = main run)')
    ap.add_argument('--out-dir', default='results/lrw_analysis')
    args = ap.parse_args()

    runs = []
    for spec in args.run:
        label, _, path = spec.partition('=')
        if not path:
            ap.error(f"--run expects LABEL=PATH, got {spec!r}")
        runs.append(load_run(label, path))
    main_run = runs[0]
    os.makedirs(args.out_dir, exist_ok=True)

    md = ["# LRW generalization results", "",
          f"Chance level for 500 words: {pct(1 / 500, 1)}. Lexicon decode = best CTC path restricted to the 500 "
          f"LRW words; greedy = unconstrained best path (a word counts only if every letter is right).", ""]
    for r in runs:
        info = r.get('run_info') or {}
        md.append(f"- **{r['_label']}**: `{r['_path']}` | model {r.get('model_config')} | epoch {r.get('epoch', 'n/a')}"
                  + (f" | commit {info.get('commit')}" if info.get('commit') else ''))
    md += ["", "## Headline", ""] + main_table(runs)
    md += ["", "## Homophene words", ""] + homophene_section(runs, main_run)
    md += ["", "## Accuracy by frame reliability", ""] + unreliable_section(runs)
    md += ["", "## Fusion gate", ""] + gate_section(runs)
    md += ["", "## Significance", ""] + paired_section(runs)
    md += ["", f"## Per-word and confusion analysis ({main_run['_label']})", ""] + word_section(main_run)
    figs = make_figures(runs, args.out_dir)
    if figs:
        md += ["", "## Figures", ""] + [f"- `{os.path.basename(f)}`" for f in figs]

    path = os.path.join(args.out_dir, 'lrw_results.md')
    with open(path, 'w') as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nWrote {path}" + "".join(f"\nWrote {f}" for f in figs))


if __name__ == '__main__':
    main()
