"""
evaluator.py
============
Evaluasi & statistik kualitatif puisi yang di-generate:
  - Lexical diversity (TTR, MTLD-approx)
  - Rhyme detection (akhiran baris)
  - Perplexity-like score (log-prob pada model)
  - Repetition penalty score
  - Vocabulary overlap vs korpus asli
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Optional

from markov_engine import MarkovModel, _tokenize_word


# ─────────────────────────────────────────────────────────────
# Basic text stats
# ─────────────────────────────────────────────────────────────
def lexical_diversity(text: str) -> dict:
    """
    Type-Token Ratio (TTR) dan ukuran vocab.
    TTR mendekati 1.0 = sangat beragam, mendekati 0 = repetitif.
    """
    tokens = re.findall(r"\b\w+\b", text.lower())
    if not tokens:
        return {"ttr": 0.0, "tokens": 0, "types": 0}
    ttr = len(set(tokens)) / len(tokens)
    return {"ttr": round(ttr, 4), "tokens": len(tokens), "types": len(set(tokens))}


def rhyme_score(text: str, n_chars: int = 3) -> dict:
    """
    Deteksi rima: bandingkan n_chars terakhir tiap baris.
    Kembalikan frekuensi rima & rhyme_density.
    """
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if len(lines) < 2:
        return {"rhyme_density": 0.0, "rhyme_pairs": 0, "endings": []}

    endings = []
    for line in lines:
        words = re.findall(r"\b\w+\b", line.lower())
        if words:
            endings.append(words[-1][-n_chars:])

    pairs = 0
    for i in range(len(endings) - 1):
        if endings[i] == endings[i + 1]:
            pairs += 1
        # Cek rima selang (ABAB)
        if i + 2 < len(endings) and endings[i] == endings[i + 2]:
            pairs += 1

    density = pairs / max(len(lines) - 1, 1)
    return {
        "rhyme_density": round(density, 4),
        "rhyme_pairs"  : pairs,
        "endings"      : endings,
    }


def repetition_score(text: str) -> float:
    """
    Skor repetisi (0 = tidak ada repetisi, 1 = semua kata sama).
    Dihitung dari proporsi bigram yang muncul lebih dari sekali.
    """
    tokens = re.findall(r"\b\w+\b", text.lower())
    if len(tokens) < 2:
        return 0.0
    bigrams  = [(tokens[i], tokens[i+1]) for i in range(len(tokens)-1)]
    counts   = Counter(bigrams)
    repeated = sum(1 for v in counts.values() if v > 1)
    return round(repeated / len(bigrams), 4)


# ─────────────────────────────────────────────────────────────
# Model-based perplexity (word mode only)
# ─────────────────────────────────────────────────────────────
def perplexity(text: str, model: MarkovModel) -> float:
    """
    Approx perplexity = exp(-avg log-prob per token).
    Makin rendah = teks lebih 'probable' menurut model.
    Berguna untuk bandingkan kualitas hasil generasi.
    """
    if model.mode != "word":
        raise ValueError("Perplexity hanya untuk mode='word'")

    tokens    = _tokenize_word(text)
    log_probs = []

    for i in range(len(tokens) - model.order):
        key = tuple(tokens[i : i + model.order])
        nxt = tokens[i + model.order]
        if key in model.chain:
            counter = model.chain[key]
            total   = sum(counter.values())
            prob    = counter.get(nxt, 0) / total
            if prob > 0:
                log_probs.append(math.log(prob))

    if not log_probs:
        return float("inf")

    avg_lp = sum(log_probs) / len(log_probs)
    return round(math.exp(-avg_lp), 4)


# ─────────────────────────────────────────────────────────────
# Vocabulary overlap dengan korpus asli
# ─────────────────────────────────────────────────────────────
def vocab_overlap(generated: str, reference_corpus: list[str]) -> dict:
    """
    Berapa persen kata dalam puisi generated yang ada di korpus referensi.
    Overlap tinggi = "dalam kosa kata pengarang", rendah = OOV/noise.
    """
    gen_words = set(re.findall(r"\b\w+\b", generated.lower()))
    all_ref   = set()
    for text in reference_corpus:
        all_ref.update(re.findall(r"\b\w+\b", text.lower()))

    if not gen_words:
        return {"overlap": 0.0, "oov_words": []}

    overlap_words = gen_words & all_ref
    oov_words     = gen_words - all_ref
    return {
        "overlap"   : round(len(overlap_words) / len(gen_words), 4),
        "oov_words" : sorted(oov_words),
    }


# ─────────────────────────────────────────────────────────────
# Full evaluation report
# ─────────────────────────────────────────────────────────────
def evaluate(
    poem: str,
    model: Optional[MarkovModel] = None,
    reference_corpus: Optional[list[str]] = None,
) -> dict:
    """Jalankan semua evaluator dan kembalikan satu dict."""
    report = {}
    report["lexical"]    = lexical_diversity(poem)
    report["rhyme"]      = rhyme_score(poem)
    report["repetition"] = repetition_score(poem)

    if model:
        try:
            report["perplexity"] = perplexity(poem, model)
        except Exception:
            report["perplexity"] = None

    if reference_corpus:
        report["vocab_overlap"] = vocab_overlap(poem, reference_corpus)

    return report


def print_report(poem: str, report: dict) -> None:
    """Pretty-print laporan evaluasi."""
    print("=" * 50)
    print(poem)
    print("=" * 50)
    lex = report["lexical"]
    print(f"📊 Lexical diversity  : TTR={lex['ttr']}  ({lex['types']} types / {lex['tokens']} tokens)")

    rh = report["rhyme"]
    print(f"🎵 Rhyme density      : {rh['rhyme_density']}  ({rh['rhyme_pairs']} pairs)")
    print(f"   Endings            : {' | '.join(rh['endings'])}")

    print(f"🔁 Repetition score   : {report['repetition']}  (0=none, 1=all repeat)")

    if "perplexity" in report and report["perplexity"] is not None:
        print(f"🧮 Perplexity         : {report['perplexity']}  (lower=more natural)")

    if "vocab_overlap" in report:
        ov = report["vocab_overlap"]
        print(f"📚 Vocab overlap      : {ov['overlap']:.1%}")
        if ov["oov_words"]:
            print(f"   OOV words         : {', '.join(ov['oov_words'][:10])}")
    print()
