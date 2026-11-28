"""LRW (Lip Reading in the Wild) word vocabulary and phoneme pronunciations.

The 500 words are a fixed list (data/lrw_words.txt, one per line, lower-case, built once from the
dataset's word folders by scripts/build_lrw_vocab.py). Phonemes come from the CMU Pronouncing
Dictionary (first pronunciation, stress digits stripped, lower-cased) so they land in the same
alphabet as Config.PHONEMES / src.viseme_mapping. Every one of the 500 words is covered by CMUdict
(checked by scripts/build_lrw_vocab.py) — no manual pronunciation table is needed.
"""
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
WORDS_FILE = os.path.join(_HERE, '..', 'data', 'lrw_words.txt')

_cmu = None
_word_phonemes_cache = None


def load_words():
    """The LRW words, lower-case, in the fixed canonical order of data/lrw_words.txt."""
    with open(WORDS_FILE) as f:
        return [w.strip().lower() for w in f if w.strip()]


def _strip_stress(phone):
    """CMUdict ARPAbet phone ('AH0', 'T', ...) -> project phoneme alphabet ('ah', 't', ...)."""
    return phone[:-1].lower() if phone and phone[-1].isdigit() else phone.lower()


def _cmudict():
    global _cmu
    if _cmu is None:
        import cmudict
        _cmu = cmudict.dict()
    return _cmu


def word_to_phonemes(word):
    """word (any case) -> list of phonemes in Config.PHONEMES' alphabet, from CMUdict's first
    pronunciation. Falls back to ['sil'] for a word CMUdict does not cover."""
    prons = _cmudict().get(word.lower())
    if not prons:
        return ['sil']
    return [_strip_stress(p) for p in prons[0]]


def word_phonemes_table(words=None):
    """{word: [phonemes]} for every word (load_words() if not given); cached after the first call."""
    global _word_phonemes_cache
    if words is None:
        if _word_phonemes_cache is None:
            _word_phonemes_cache = {w: word_to_phonemes(w) for w in load_words()}
        return _word_phonemes_cache
    return {w: word_to_phonemes(w) for w in words}


def homophene_groups(words=None):
    """LRW words whose phoneme sequence maps to an identical viseme sequence (indistinguishable on
    the lips), mirroring src.metrics.letter_homophene_groups() for GRID letters."""
    from collections import defaultdict
    from src.viseme_mapping import viseme_mapper

    table = word_phonemes_table(words)
    groups = defaultdict(list)
    for word, phonemes in table.items():
        groups[tuple(viseme_mapper.phoneme_to_viseme_sequence(phonemes))].append(word)
    return [sorted(g) for g in groups.values() if len(g) > 1]
