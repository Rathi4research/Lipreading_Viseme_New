"""LRW (Lip Reading in the Wild) dataset: the same batch shape as src.data_loader.GRIDDataset, so
the trainer, losses and (non-GRID-grammar) metrics run unchanged on either dataset.

Frames come from scripts/preprocess_lrw.py's output:
    <preprocessed_dir>/<split>/<word>/<utt>.npy        uint8 (T<=29, size, size) mouth crops
    <preprocessed_dir>/<split>/<word>/<utt>.meta.npz   same fields as scripts/preprocess.py, plus
                                                        word_duration (seconds, from the LRW .txt)

Unlike GRID, LRW has no per-clip alignment file: each clip is centred on one word, lasting
word_duration seconds within the fixed 29-frame (1.16 s) clip. Per-frame phoneme/viseme/word labels
spread the word's CMUdict phonemes evenly across that centred window (frames outside it are
silence) — the LRW analogue of GRIDDataset.load_alignment.
"""
import logging
import os

import numpy as np
import torch
from torch.utils.data import Dataset

from src.config import Config
from src.data_loader import frame_quality, meta_path_for, prepare_frames, time_mask
from src.decoding import sentence_from_words, text_to_indices
from src.lrw_vocab import word_phonemes_table
from src.viseme_mapping import viseme_mapper

logger = logging.getLogger(__name__)


def lrw_frame_labels(word, duration, num_frames, num_valid_frames, fps=None):
    """Per-frame (phoneme, viseme, word) index sequences for one LRW clip.

    The word is centred in the clip; word_duration (seconds, from the LRW .txt file; None/<=0 if
    missing) sets how many of the num_frames frames it covers. Its phonemes (src.lrw_vocab) are
    spread evenly across that span; frames outside it are silence. Frames at/after
    num_valid_frames are padding and get label -1 (ignored by the losses and metrics), exactly as
    GRIDDataset.load_alignment does for GRID.
    """
    fps = fps or Config.TARGET_FPS
    phonemes = word_phonemes_table().get(word, ['sil'])

    frame_phonemes = ['sil'] * num_frames
    frame_words = ['sil'] * num_frames
    dur_frames = max(1, min(num_frames, round(duration * fps))) if duration and duration > 0 else num_frames
    center = num_frames // 2
    start = max(0, center - dur_frames // 2)
    end = min(num_frames, start + dur_frames)
    span = max(end - start, 1)
    for t in range(start, end):
        idx = min(int((t - start) / span * len(phonemes)), len(phonemes) - 1)
        frame_phonemes[t] = phonemes[idx]
        frame_words[t] = word

    phoneme_to_idx = {p: i for i, p in enumerate(Config.PHONEMES)}
    phoneme_indices = [phoneme_to_idx.get(p, 0) for p in frame_phonemes]
    viseme_indices = viseme_mapper.phoneme_to_viseme_sequence(frame_phonemes)
    word_to_idx = {w: i for i, w in enumerate(Config.VOCABULARY)}
    word_indices = [word_to_idx.get(w, word_to_idx['sil']) for w in frame_words]

    if num_valid_frames < num_frames:
        for t in range(num_valid_frames, num_frames):
            phoneme_indices[t] = viseme_indices[t] = word_indices[t] = -1
    return phoneme_indices, viseme_indices, word_indices


class LRWDataset(Dataset):
    """One LRW split (train/val/test) as (frames, word target, per-frame labels, quality signals).

    corrupt_ratio: same controlled-robustness-test meaning as GRIDDataset (replace ~that share of
    frames and flag them unreliable).
    """

    def __init__(self, preprocessed_dir=None, split='train', words=None, max_samples_per_subject=None,
                 augment=False, corrupt_ratio=0.0, min_detected_ratio=None):
        self.preprocessed_dir = preprocessed_dir or Config.LRW_PREPROCESSED_DIR
        self.split = split
        self.augment = augment
        self.corrupt_ratio = corrupt_ratio
        min_detected_ratio = Config.MIN_DETECTED_RATIO if min_detected_ratio is None else min_detected_ratio

        split_dir = os.path.join(self.preprocessed_dir, split)
        available = sorted(d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d))) \
            if os.path.isdir(split_dir) else []
        word_filter = set(w.lower() for w in words) if words else None
        self.words = [w for w in available if word_filter is None or w in word_filter]

        self.samples = []
        self.skipped = []
        for word in self.words:
            word_dir = os.path.join(split_dir, word)
            utts = sorted(f[:-len('.npy')] for f in os.listdir(word_dir) if f.endswith('.npy'))
            word_samples = []
            for utt in utts:
                npy_path = os.path.join(word_dir, utt + '.npy')
                meta_path = meta_path_for(npy_path)
                meta_path = meta_path if os.path.exists(meta_path) else None
                if meta_path:
                    with np.load(meta_path) as meta:
                        ratio = float(np.mean(meta['detected']))
                    if ratio < min_detected_ratio:
                        self.skipped.append((word, utt, ratio))
                        continue
                word_samples.append({'npy_path': npy_path, 'meta_path': meta_path, 'word': word,
                                     'utterance_id': utt})
            if max_samples_per_subject is not None:
                word_samples = word_samples[:max_samples_per_subject]
            self.samples.extend(word_samples)

        skipped = f", skipped {len(self.skipped)} with face detected in < {min_detected_ratio:.0%} of frames" \
            if self.skipped else ""
        print(f"Loaded {len(self.samples)} LRW '{split}' samples from {len(self.words)} words{skipped}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        T = Config.SEQUENCE_LENGTH

        frames = np.load(sample['npy_path'])[:T]
        num_valid_frames = len(frames)
        video_tensor, masked = prepare_frames(frames, augment=self.augment, return_mask=True)

        meta = duration = None
        if sample['meta_path']:
            with np.load(sample['meta_path']) as m:
                meta = {k: m[k] for k in ('detected', 'transforms', 'size')}
                duration = float(m['word_duration']) if 'word_duration' in m else None
        quality, detected = frame_quality(meta, num_valid_frames)
        quality = torch.from_numpy(quality)
        detected = torch.from_numpy(detected)

        if self.corrupt_ratio > 0:
            g = torch.Generator().manual_seed(idx)
            num_masks = max(1, int(round(self.corrupt_ratio * num_valid_frames / 8)))
            video_tensor, corrupted = time_mask(video_tensor, num_masks=num_masks, max_len=12, generator=g)
            masked = masked | corrupted
        quality[masked, 0] = 1.0

        if num_valid_frames < T:
            padding = torch.zeros((T - num_valid_frames, *video_tensor.shape[1:]))
            video_tensor = torch.cat((video_tensor, padding), dim=0)
            quality = torch.cat((quality, torch.zeros(T - num_valid_frames, quality.shape[1])), dim=0)
            detected = torch.cat((detected, torch.zeros(T - num_valid_frames, dtype=torch.bool)), dim=0)

        word = sample['word']
        phonemes, visemes, word_labels = lrw_frame_labels(word, duration, T, num_valid_frames)
        sentence = sentence_from_words([word])
        ambiguity_scores = [viseme_mapper.get_ambiguity_score(v) if v >= 0 else 0.0 for v in visemes]

        return {
            'frames': video_tensor,
            'length': num_valid_frames,
            'phonemes': torch.LongTensor(phonemes),
            'visemes': torch.LongTensor(visemes),
            'word_labels': torch.LongTensor(word_labels),
            'ambiguity_scores': torch.FloatTensor(ambiguity_scores),
            'quality': quality,
            'detected': detected,
            'sentence': sentence,
            'target': torch.LongTensor(text_to_indices(sentence)),
            'words': [word],
            'subject': 'lrw',  # LRW has no speaker identity: every clip uses the "unknown speaker" slot
            'utterance_id': f"{word}/{sample['utterance_id']}",
        }
