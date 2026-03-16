"""
author_profiles.py
==================
Bangun profil Markov per penulis, simpan/load,
dan sediakan API tingkat tinggi untuk:
  - generate gaya satu penulis
  - blend dua penulis
  - generate semua penulis sekaligus (batch)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd

from markov_engine import MarkovModel, StyleBlender


class AuthorProfileLibrary:
    """
    Koleksi model Markov per penulis.
    Bisa disimpan ke disk dan dimuat kembali tanpa re-training.
    """

    def __init__(self, order: int = 2, mode: str = "word"):
        self.order   = order
        self.mode    = mode
        self._models: dict[str, MarkovModel] = {}

    # ── Build ──────────────────────────────────────────────────
    def build_all(self, df: pd.DataFrame, min_poems: int = 3) -> "AuthorProfileLibrary":
        """Latih satu model per penulis (hanya yang punya ≥ min_poems puisi)."""
        counts = df["author"].value_counts()
        eligible = counts[counts >= min_poems].index.tolist()
        print(f"🔨 Building {len(eligible)} author profiles (min_poems={min_poems})...")

        for author in eligible:
            corpus = df[df["author"] == author]["puisi"].tolist()
            model  = MarkovModel(order=self.order, mode=self.mode)
            model.train(corpus)
            self._models[author] = model

        print(f"✅ {len(self._models)} profiles ready.")
        return self

    def build_global(self, df: pd.DataFrame) -> "AuthorProfileLibrary":
        """Model dari seluruh korpus (semua penulis)."""
        corpus = df["puisi"].tolist()
        model  = MarkovModel(order=self.order, mode=self.mode)
        model.train(corpus)
        self._models["__global__"] = model
        print("✅ Global model ready.")
        return self

    # ── Access ─────────────────────────────────────────────────
    def _resolve(self, author: str) -> str:
        """
        Cari nama penulis dengan 3 strategi (case-insensitive):
        1. Exact match
        2. Substring match  → 'Sapardi' cocok ke 'Sapardi Djoko Damono'
        3. Semua kata input ada dalam nama → 'Djoko Damono' cocok
        Kalau ada lebih dari 1 kandidat, pilih yang paling pendek (paling spesifik).
        """
        if author in self._models:
            return author
        query = author.lower()
        available = [a for a in self._models if a != "__global__"]

        # Substring match
        matches = [a for a in available if query in a.lower()]
        if not matches:
            # Semua kata query ada dalam nama
            words = query.split()
            matches = [a for a in available if all(w in a.lower() for w in words)]

        if not matches:
            # Saran: penulis yang berbagi minimal satu kata
            words = query.split()
            suggestions = sorted(
                {a for a in available for w in words if w in a.lower()},
                key=lambda a: sum(w in a.lower() for w in words),
                reverse=True,
            )[:5]
            msg = (
                f"\n❌ Penulis '{author}' tidak ditemukan dalam dataset."
                f"\n   Dataset ini berisi {len(available):,} penulis dari komunitas puisi online,"
                f"\n   bukan antologi resmi — jadi nama besar seperti Chairil Anwar atau Sapardi"
                f"\n   kemungkinan tidak ada."
            )
            if suggestions:
                msg += f"\n\n   Mungkin maksud kamu salah satu ini?"
                for s in suggestions:
                    n = sum(1 for a in available if a == s)
                    msg += f"\n     • {s}"
            msg += f"\n\n   Lihat semua penulis: python scripts/generate.py --list-authors"
            raise KeyError(msg)

        # Pilih kandidat terpendek (paling tepat)
        best = sorted(matches, key=len)[0]
        if best != author:
            print(f"🔍 '{author}' → '{best}'")
        return best

    def get(self, author: str) -> MarkovModel:
        return self._models[self._resolve(author)]

    @property
    def authors(self) -> list[str]:
        return [a for a in self._models if a != "__global__"]

    # ── Generate ───────────────────────────────────────────────
    def generate(
        self,
        author: str = "__global__",
        use_beam: bool = False,
        **kwargs,
    ) -> str:
        model = self.get(author)
        if use_beam:
            poem = model.beam_generate(**{k: v for k, v in kwargs.items()
                                          if k in ("beam_width", "max_tokens", "temperature", "seed")})
        else:
            poem = model.generate(**kwargs)
        resolved = self._resolve(author) if author != "__global__" else "__global__"
        label = resolved if resolved != "__global__" else "Global Corpus"
        return f"── {label} ──\n{poem}"

    def blend(
        self,
        author_a: str,
        author_b: str,
        alpha: float = 0.5,
        **kwargs,
    ) -> str:
        """Generate puisi campuran dua penulis."""
        name_a = self._resolve(author_a)
        name_b = self._resolve(author_b)
        ma = self._models[name_a]
        mb = self._models[name_b]
        blender = StyleBlender(ma, mb, alpha=alpha)
        poem = blender.generate(**kwargs)
        pct_a = int(alpha * 100)
        return f"── Blend: {name_a} ({pct_a}%) + {name_b} ({100-pct_a}%) ──\n{poem}"

    def batch_generate(
        self,
        authors: Optional[list[str]] = None,
        n_per_author: int = 1,
        **kwargs,
    ) -> list[dict]:
        """Generate puisi untuk banyak penulis sekaligus."""
        targets = authors or self.authors
        results = []
        for author in targets:
            for i in range(n_per_author):
                seed = kwargs.pop("seed", None)
                poem = self._models[author].generate(seed=seed, **kwargs)
                results.append({"author": author, "variant": i + 1, "poem": poem})
        return results

    # ── Persistence ────────────────────────────────────────────
    def save(self, directory: str) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        meta = {"order": self.order, "mode": self.mode, "authors": list(self._models.keys())}
        (d / "_meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        for author, model in self._models.items():
            safe_name = author.replace("/", "_").replace(" ", "_")
            model.save(str(d / f"{safe_name}.json"))
        print(f"💾 Library saved → {directory}/  ({len(self._models)} models)")

    @classmethod
    def load(cls, directory: str) -> "AuthorProfileLibrary":
        d    = Path(directory)
        meta = json.loads((d / "_meta.json").read_text(encoding="utf-8"))
        lib  = cls(order=meta["order"], mode=meta["mode"])
        for author in meta["authors"]:
            safe_name = author.replace("/", "_").replace(" ", "_")
            path = d / f"{safe_name}.json"
            if path.exists():
                lib._models[author] = MarkovModel.load(str(path))
        print(f"📂 Library loaded ← {directory}/  ({len(lib._models)} models)")
        return lib
