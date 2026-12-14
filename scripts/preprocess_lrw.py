"""Pre-extract mouth-region crops from LRW (Lip Reading in the Wild) videos.

LRW layout: <lrw-dir>/<WORD>/<split>/<WORD>_NNNNN.mp4, each with a matching
<WORD>_NNNNN.txt containing a "Duration: <seconds>" line for the spoken word, which is centred in
the clip. Output, read by src/lrw_data.py:

    <output-dir>/<split>/<word>/<utt>.npy        uint8 (T<=29, size, size) mouth crops
    <output-dir>/<split>/<word>/<utt>.meta.npz   same fields as scripts/preprocess.py, plus
                                                  word_duration (seconds, from the .txt file)

Word folders are lower-cased in the output so the project's a-z CTC alphabet applies unchanged.
Clips are subsampled per word with a fixed seed (--train-per-word / --val-per-word; --test-per-word
default: all) so the same subset is produced every run; the choice is written to
<output-dir>/manifest.json. Resumable: an existing .npy is left alone (re-running only fills gaps).

Example:
    python scripts/preprocess_lrw.py --lrw-dir /path/to/lipread_mp4 --output-dir data/lrw_preprocessed
"""
import argparse
import json
import os
import random
import sys
import tarfile
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.preprocess import _init_worker, extract_lip_sequence  # noqa: E402

try:
    import dlib
except ImportError:  # reported in main() so --help still works without dlib
    dlib = None

DEFAULT_SIZE = 96
DEFAULT_CROP_SCALE = 1.4
DEFAULT_SMOOTH_WINDOW = 12
DEFAULT_MAX_FRAMES = 29


def read_duration(txt_path):
    """Seconds the target word spans, from LRW's '<WORD>_NNNNN.txt' ('Duration: 0.24 ...' line)."""
    try:
        with open(txt_path) as f:
            for line in f:
                if line.startswith('Duration:'):
                    return float(line.split(':', 1)[1].strip().split()[0])
    except (OSError, ValueError, IndexError):
        pass
    return None


def process_clip(task):
    out_path = task['out_path']
    if os.path.exists(out_path):
        return 'skipped'
    try:
        frames, meta = extract_lip_sequence(task['video_path'], task['size'], task['max_frames'],
                                            task['pad_ratio'], task['crop_mode'], task['smooth_window'],
                                            task['crop_scale'], return_meta=True)
        if not frames:
            return f"error: no frames in {task['video_path']}"
        duration = read_duration(task['txt_path'])
        meta['word_duration'] = np.array(duration if duration is not None else -1.0, dtype=np.float32)
        np.savez_compressed(out_path[:-len('.npy')] + '.meta.npz', **meta)
        # Write frames last: the .npy's existence marks the clip as done (resumable runs)
        np.save(out_path, np.asarray(frames, dtype=np.uint8))
        if not meta['detected'].all():
            return f"ok (no face in {int((~meta['detected']).sum())}/{len(frames)} frames)"
        return 'ok'
    except Exception as e:  # keep going; report at the end
        return f"error: {task['video_path']}: {e}"


def select_clips(files, n, seed, key):
    """Deterministic subset of `files` (all of them if n is None or >= len(files))."""
    if n is None or n >= len(files):
        return files
    rng = random.Random(f"{seed}-{key}")
    return sorted(rng.sample(files, n), key=lambda p: p.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--lrw-dir', default='data/lrw_raw', help='<lrw-dir>/<WORD>/<split>/*.mp4')
    parser.add_argument('--output-dir', default='data/lrw_preprocessed', help='Where crops are written')
    parser.add_argument('--words', nargs='+', help='Words to process (default: all found in --lrw-dir)')
    parser.add_argument('--splits', nargs='+', default=['train', 'val', 'test'], choices=['train', 'val', 'test'])
    parser.add_argument('--train-per-word', type=int, default=200, help='Clips/word kept for training (default 200)')
    parser.add_argument('--val-per-word', type=int, default=10, help='Clips/word kept for validation (default 10)')
    parser.add_argument('--test-per-word', type=int, default=None, help='Clips/word kept for testing (default: all, 50)')
    parser.add_argument('--seed', type=int, default=42, help='Selection seed (default 42, matches the paper)')
    parser.add_argument('--size', type=int, default=DEFAULT_SIZE, help=f'Stored crop size (default {DEFAULT_SIZE})')
    parser.add_argument('--max-frames', type=int, default=DEFAULT_MAX_FRAMES,
                        help=f'Max frames per clip, default {DEFAULT_MAX_FRAMES} (every LRW clip is exactly this long)')
    parser.add_argument('--crop-mode', choices=['aligned', 'square', 'tight'], default='aligned')
    parser.add_argument('--crop-scale', type=float, default=DEFAULT_CROP_SCALE)
    parser.add_argument('--smooth-window', type=int, default=DEFAULT_SMOOTH_WINDOW)
    parser.add_argument('--pad-ratio', type=float, default=0.08)
    parser.add_argument('--workers', type=int, default=cpu_count(), help='Parallel processes')
    parser.add_argument('--landmarks', default='shape_predictor_68_face_landmarks.dat')
    parser.add_argument('--backup-dir',
                        help='If set, write <split>.tar.gz here after each split and skip splits already backed up')
    args = parser.parse_args()

    if dlib is None:
        sys.exit("dlib is required for preprocessing: pip install dlib "
                 "(preinstalled on Colab; on macOS needs cmake: brew install cmake)")
    if not os.path.exists(args.landmarks):
        sys.exit(f"Landmark model not found: {args.landmarks}\n"
                 "Download: wget http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2 && "
                 "bunzip2 shape_predictor_68_face_landmarks.dat.bz2")

    lrw_root, out_root = Path(args.lrw_dir), Path(args.output_dir)
    words = args.words or sorted(d.name for d in lrw_root.iterdir() if d.is_dir())
    per_word = {'train': args.train_per_word, 'val': args.val_per_word, 'test': args.test_per_word}
    out_root.mkdir(parents=True, exist_ok=True)
    if args.backup_dir:
        os.makedirs(args.backup_dir, exist_ok=True)

    manifest_path = out_root / 'manifest.json'
    manifest = json.load(open(manifest_path)) if manifest_path.exists() else {}

    print(f"LRW preprocessing: {len(words)} words, splits {args.splits}, per-word train={args.train_per_word} "
          f"val={args.val_per_word} test={args.test_per_word or 'all'}, seed={args.seed}, {args.workers} workers")

    failures = []
    for split in args.splits:
        archive = Path(args.backup_dir) / f"{split}.tar.gz" if args.backup_dir else None
        if archive and archive.exists():
            print(f"[{split}] backup already exists at {archive} - skipping")
            continue

        split_manifest = manifest.setdefault(split, {})
        tasks = []
        for word in words:
            word_dir = lrw_root / word / split
            if not word_dir.is_dir():
                continue
            videos = sorted(word_dir.glob('*.mp4'))
            chosen = select_clips(videos, per_word[split], args.seed, f"{split}-{word}")
            split_manifest[word] = [v.stem for v in chosen]

            out_dir = out_root / split / word.lower()
            out_dir.mkdir(parents=True, exist_ok=True)
            tasks += [{'video_path': str(v), 'txt_path': str(v.with_suffix('.txt')),
                      'out_path': str(out_dir / (v.stem + '.npy')), 'size': args.size,
                      'max_frames': args.max_frames, 'pad_ratio': args.pad_ratio, 'crop_mode': args.crop_mode,
                      'smooth_window': args.smooth_window, 'crop_scale': args.crop_scale} for v in chosen]

        if not tasks:
            print(f"[{split}] no clips found under {lrw_root}/*/{split} - skipping")
            continue

        with Pool(processes=args.workers, initializer=_init_worker, initargs=(args.landmarks,)) as pool:
            results = list(tqdm(pool.imap_unordered(process_clip, tasks), total=len(tasks), desc=split))

        errors = [r for r in results if r.startswith('error')]
        partial = [r for r in results if r.startswith('ok (')]
        failures.extend(errors)
        print(f"[{split}] ok={sum(r.startswith('ok') for r in results)} skipped={results.count('skipped')} "
              f"errors={len(errors)} clips_with_missed_faces={len(partial)}")

        json.dump(manifest, open(manifest_path, 'w'), indent=2)
        if archive:
            with tarfile.open(archive, 'w:gz') as tar:
                tar.add(str(out_root / split), arcname=split)
            print(f"[{split}] backup written to {archive}")

    if failures:
        print(f"\n{len(failures)} clip(s) failed (showing up to 20):")
        for e in failures[:20]:
            print("  " + e)
        sys.exit(1)
    print(f"\nLRW preprocessing complete. Manifest: {manifest_path}")


if __name__ == '__main__':
    main()
