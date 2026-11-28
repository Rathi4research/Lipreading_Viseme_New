"""One-off: list the LRW word folders and check CMU-dictionary coverage.

Run once against the downloaded dataset to (re)build data/lrw_words.txt:
    python scripts/build_lrw_vocab.py --lrw-dir /path/to/lipread_mp4
"""
import argparse
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lrw-dir', required=True, help='LRW root: <lrw-dir>/<WORD>/<split>/*.mp4')
    parser.add_argument('--out', default=os.path.join(os.path.dirname(__file__), '..', 'data', 'lrw_words.txt'))
    args = parser.parse_args()

    words = sorted(d for d in os.listdir(args.lrw_dir) if os.path.isdir(os.path.join(args.lrw_dir, d)))
    print(f"Found {len(words)} word folders")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        f.write('\n'.join(w.lower() for w in words) + '\n')
    print(f"Wrote {args.out}")

    import cmudict
    cmu = cmudict.dict()
    missing = [w for w in words if w.lower() not in cmu]
    print(f"{len(missing)} word(s) missing from CMUdict: {missing}")


if __name__ == '__main__':
    main()
