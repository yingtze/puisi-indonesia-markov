"""
markov_engine.py
================
Multi-mode Markov Chain poetry engine untuk Puisi Indonesia.

Mode yang didukung:
  - WORD   : Markov berbasis kata (default)
  - CHAR   : Markov berbasis karakter (lebih surrealis)
  - LINE   : Markov berbasis baris utuh (lebih koheren)

Fitur:
  - Temperature sampling
  - Style blending (interpolasi 2 penulis)
  - Beam search (pilih jalur terbaik dari N kandidat)
  - Serialisasi ke JSON / load kembali
"""

from __future__ import annotations

import json
import math
import re
import random
from collections import defaultdict, Counter
from pathlib import Path
from typing import Literal, Optional


# ─────────────────────────────────────────────────────────────
# Token helpers
# ─────────────────────────────────────────────────────────────
_NL  = "<NL>"   # penanda baris baru
_BOS = "<BOS>"  # begin-of-sequence
_EOS = "<EOS>"  # end-of-sequence


def _tokenize_word(text: str) -> list[str]:
    """
    Split per kata, jaga huruf & tanda hubung, sisipkan <NL>.
    Huruf kecil, tanda baca dihapus kecuali apostrof.
    """
    tokens = [_BOS]
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        # Lowercase & strip tanda baca berat
        line = re.sub(r"[^\w\s'\-]", " ", line.lower())
        words = line.split()
        tokens.extend(w for w in words if w)
        tokens.append(_NL)
    tokens.append(_EOS)
    return tokens


def _tokenize_char(text: str) -> list[str]:
    """Setiap karakter jadi token; newline jadi <NL>."""
    tokens = []
    for ch in text.lower():
        if ch == "\n":
            tokens.append(_NL)
        else:
            tokens.append(ch)
    return tokens


def _tokenize_line(text: str) -> list[str]:
    """Setiap baris non-kosong jadi satu token."""
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    return [_BOS] + lines + [_EOS]


_TOKENIZERS = {
    "word": _tokenize_word,
    "char": _tokenize_char,
    "line": _tokenize_line,
}


# ─────────────────────────────────────────────────────────────
# Markov Model
# ─────────────────────────────────────────────────────────────
class MarkovModel:
    """
    N-gram Markov model generik.
    chain: { (tok_1, ..., tok_n) -> Counter({next_tok: freq}) }
    """

    def __init__(self, order: int = 2, mode: Literal["word", "char", "line"] = "word"):
        self.order  = order
        self.mode   = mode
        self.chain: dict[tuple, Counter] = defaultdict(Counter)
        self.starts: list[tuple] = []

    # ── Training ──────────────────────────────────────────────
    def train(self, corpus: list[str]) -> "MarkovModel":
        self.chain.clear()
        self.starts.clear()
        tokenize = _TOKENIZERS[self.mode]

        for text in corpus:
            tokens = tokenize(text)
            if len(tokens) < self.order + 1:
                continue
            self.starts.append(tuple(tokens[: self.order]))
            for i in range(len(tokens) - self.order):
                key  = tuple(tokens[i : i + self.order])
                nxt  = tokens[i + self.order]
                self.chain[key][nxt] += 1

        total_states = len(self.chain)
        total_trans  = sum(sum(c.values()) for c in self.chain.values())
        print(
            f"✅ Trained  mode={self.mode} order={self.order} | "
            f"states={total_states:,} | transitions={total_trans:,} | "
            f"corpus={len(corpus)} teks"
        )
        return self

    # ── Sampling ──────────────────────────────────────────────
    def _sample(self, counter: Counter, temperature: float, rng: random.Random) -> str:
        items  = list(counter.keys())
        counts = [counter[k] for k in items]

        if temperature == 1.0:
            return rng.choices(items, weights=counts, k=1)[0]

        # Scaled softmax-like: w_i = count_i ^ (1/T)
        scaled = [c ** (1.0 / max(temperature, 1e-6)) for c in counts]
        total  = sum(scaled)
        scaled = [s / total for s in scaled]
        return rng.choices(items, weights=scaled, k=1)[0]

    # ── Generate (word mode) ───────────────────────────────────
    def _generate_word(
        self,
        max_lines: int,
        max_words_per_line: int,
        temperature: float,
        rng: random.Random,
        first_word: Optional[str],
    ) -> str:
        if not self.starts:
            raise RuntimeError("Model belum dilatih.")

        # Pilih starting state
        if first_word:
            candidates = [s for s in self.starts if s[0] == first_word.lower()]
            start = rng.choice(candidates) if candidates else rng.choice(self.starts)
        else:
            start = rng.choice(self.starts)

        current  = list(start)
        cur_line : list[str] = []
        lines    : list[str] = []

        for tok in current:
            if tok not in (_BOS, _NL, _EOS):
                cur_line.append(tok)

        max_iters = max_lines * max_words_per_line * 3
        for _ in range(max_iters):
            key = tuple(current[-self.order :])
            if key not in self.chain:
                break
            nxt = self._sample(self.chain[key], temperature, rng)

            if nxt in (_EOS, _BOS):
                break
            if nxt == _NL:
                if cur_line:
                    lines.append(" ".join(cur_line))
                    cur_line = []
                    if len(lines) >= max_lines:
                        break
            else:
                cur_line.append(nxt)
                if len(cur_line) >= max_words_per_line:
                    lines.append(" ".join(cur_line))
                    cur_line = []
                    if len(lines) >= max_lines:
                        break
            current.append(nxt)

        if cur_line:
            lines.append(" ".join(cur_line))
        return "\n".join(lines)

    # ── Generate (char mode) ───────────────────────────────────
    def _generate_char(
        self,
        max_chars: int,
        temperature: float,
        rng: random.Random,
    ) -> str:
        if not self.starts:
            raise RuntimeError("Model belum dilatih.")
        current = list(rng.choice(self.starts))
        out: list[str] = []

        for _ in range(max_chars):
            key = tuple(current[-self.order :])
            if key not in self.chain:
                break
            nxt = self._sample(self.chain[key], temperature, rng)
            out.append("\n" if nxt == _NL else nxt)
            current.append(nxt)

        return "".join(out).strip()

    # ── Generate (line mode) ───────────────────────────────────
    def _generate_line(
        self,
        max_lines: int,
        temperature: float,
        rng: random.Random,
    ) -> str:
        if not self.starts:
            raise RuntimeError("Model belum dilatih.")
        current = list(rng.choice(self.starts))
        lines: list[str] = [t for t in current if t not in (_BOS, _EOS)]

        for _ in range(max_lines * 3):
            key = tuple(current[-self.order :])
            if key not in self.chain:
                break
            nxt = self._sample(self.chain[key], temperature, rng)
            if nxt == _EOS:
                break
            if nxt != _BOS:
                lines.append(nxt)
            current.append(nxt)
            if len(lines) >= max_lines:
                break

        return "\n".join(lines[:max_lines])

    # ── Unified generate ──────────────────────────────────────
    def generate(
        self,
        max_lines: int = 12,
        max_words_per_line: int = 8,
        max_chars: int = 600,
        temperature: float = 1.0,
        seed: Optional[int] = None,
        first_word: Optional[str] = None,
    ) -> str:
        rng = random.Random(seed)
        if self.mode == "word":
            return self._generate_word(max_lines, max_words_per_line, temperature, rng, first_word)
        elif self.mode == "char":
            return self._generate_char(max_chars, temperature, rng)
        else:  # line
            return self._generate_line(max_lines, temperature, rng)

    # ── Beam Search (word mode only) ───────────────────────────
    def beam_generate(
        self,
        beam_width: int = 4,
        max_tokens: int = 80,
        temperature: float = 1.0,
        seed: Optional[int] = None,
    ) -> str:
        """
        Beam search: ekspansi N jalur secara paralel,
        pilih jalur dengan log-probability tertinggi.
        Menghasilkan puisi yang lebih 'rapi' dari greedy.
        """
        if self.mode != "word":
            raise ValueError("beam_generate hanya untuk mode='word'")
        if not self.starts:
            raise RuntimeError("Model belum dilatih.")

        rng   = random.Random(seed)
        start = rng.choice(self.starts)

        # Beam: list of (log_prob, token_list)
        beams = [(0.0, list(start))]

        for _ in range(max_tokens):
            new_beams: list[tuple[float, list]] = []
            for log_prob, tokens in beams:
                key = tuple(tokens[-self.order :])
                if key not in self.chain:
                    new_beams.append((log_prob, tokens))
                    continue
                counter = self.chain[key]
                total   = sum(counter.values())

                # Ambil top beam_width kandidat
                top_next = counter.most_common(beam_width)
                for nxt, freq in top_next:
                    p     = freq / total
                    t_lp  = log_prob + math.log(max(p, 1e-12))
                    new_beams.append((t_lp, tokens + [nxt]))

                if not top_next:
                    new_beams.append((log_prob, tokens))

            # Pertahankan beam_width jalur terbaik
            new_beams.sort(key=lambda x: x[0], reverse=True)
            beams = new_beams[:beam_width]

            # Cek apakah semua beams sudah EOS
            if all(b[1][-1] == _EOS for b in beams):
                break

        best_tokens = beams[0][1]
        # Render ke teks
        lines, cur = [], []
        for tok in best_tokens:
            if tok in (_BOS, _EOS):
                continue
            if tok == _NL:
                if cur:
                    lines.append(" ".join(cur))
                    cur = []
            else:
                cur.append(tok)
        if cur:
            lines.append(" ".join(cur))
        return "\n".join(lines)

    # ── Serialization ─────────────────────────────────────────
    def save(self, path: str) -> None:
        data = {
            "order" : self.order,
            "mode"  : self.mode,
            "starts": [list(s) for s in self.starts],
            "chain" : {json.dumps(list(k), ensure_ascii=False): dict(v) for k, v in self.chain.items()},
        }
        Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        size_kb = Path(path).stat().st_size / 1024
        print(f"💾 Model saved → {path} ({size_kb:.1f} KB)")

    @classmethod
    def load(cls, path: str) -> "MarkovModel":
        data   = json.loads(Path(path).read_text(encoding="utf-8"))
        model  = cls(order=data["order"], mode=data["mode"])
        model.starts = [tuple(s) for s in data["starts"]]
        model.chain  = defaultdict(
            Counter,
            {tuple(json.loads(k)): Counter(v) for k, v in data["chain"].items()}
        )
        print(f"📂 Model loaded ← {path} | states={len(model.chain):,}")
        return model


# ─────────────────────────────────────────────────────────────
# Style Blending
# ─────────────────────────────────────────────────────────────
class StyleBlender:
    """
    Interpolasi chain dua model Markov.
    alpha=1.0 → 100% model_a
    alpha=0.0 → 100% model_b
    alpha=0.5 → campuran 50/50
    """

    def __init__(self, model_a: MarkovModel, model_b: MarkovModel, alpha: float = 0.5):
        assert model_a.order == model_b.order, "Order harus sama"
        assert model_a.mode  == model_b.mode,  "Mode harus sama"
        self.alpha   = alpha
        self._merged = self._blend(model_a, model_b)

    def _blend(self, a: MarkovModel, b: MarkovModel) -> MarkovModel:
        merged       = MarkovModel(order=a.order, mode=a.mode)
        merged.starts = a.starts + b.starts
        all_keys     = set(a.chain.keys()) | set(b.chain.keys())

        for key in all_keys:
            ca = a.chain.get(key, Counter())
            cb = b.chain.get(key, Counter())
            all_next = set(ca.keys()) | set(cb.keys())
            blended  = Counter()
            for tok in all_next:
                val = self.alpha * ca.get(tok, 0) + (1 - self.alpha) * cb.get(tok, 0)
                if val > 0:
                    blended[tok] = val
            merged.chain[key] = blended

        total = len(merged.chain)
        print(f"✅ Blended  alpha={self.alpha:.2f} | merged states={total:,}")
        return merged

    def generate(self, **kwargs) -> str:
        return self._merged.generate(**kwargs)
