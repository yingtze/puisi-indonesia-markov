#!/usr/bin/env python3
"""
generate.py — CLI untuk Puisi Indonesia Markov Generator
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))

# ── Rich setup ────────────────────────────────────────────────
try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich import print as rprint
    from rich.text import Text
    from rich.rule import Rule
    RICH = True
except ImportError:
    RICH = False

console = Console() if RICH else None


def err(title: str, message: str, hint: str = None):
    """Tampilkan pesan error yang rapi lalu exit."""
    if RICH:
        body = message
        if hint:
            body += f"\n\n[dim]{hint}[/dim]"
        console.print(Panel(body, title=f"[bold red]✗ {title}[/bold red]", border_style="red"))
    else:
        print(f"\n✗ {title}\n{message}")
        if hint:
            print(f"\n  → {hint}")
    sys.exit(1)


def ok(msg: str):
    if RICH:
        console.print(f"[green]✔[/green] {msg}")
    else:
        print(f"✔ {msg}")


def info(msg: str):
    if RICH:
        console.print(f"[cyan]ℹ[/cyan]  {msg}")
    else:
        print(msg)


def print_poem(block: str):
    if not RICH:
        print(block)
        return
    lines = block.split("\n")
    title_line = lines[0].strip("─ ")
    body = "\n".join(lines[1:]).strip()
    console.print(Panel(
        Text(body, style="italic"),
        title=f"[bold magenta]{title_line}[/bold magenta]",
        border_style="magenta",
        padding=(1, 2),
    ))


# ── Imports ───────────────────────────────────────────────────
from loader import load_dataset, preprocess
from author_profiles import AuthorProfileLibrary
from evaluator import evaluate, print_report


def get_or_build_library(args, df) -> AuthorProfileLibrary:
    model_dir = "outputs/models"
    if os.path.exists(f"{model_dir}/_meta.json") and not args.rebuild:
        return AuthorProfileLibrary.load(model_dir)
    lib = AuthorProfileLibrary(order=args.order, mode=args.mode)
    lib.build_all(df, min_poems=args.min_poems)
    lib.build_global(df)
    lib.save(model_dir)
    return lib


def main():
    parser = argparse.ArgumentParser(
        description="🌺 Puisi Indonesia — Markov Chain Generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
contoh:
  python generate.py --author "Siti Halimah" --lines 12
  python generate.py --blend "W.S. Rendra" "Fifit Lf" --alpha 0.6
  python generate.py --mode char --temperature 0.9
  python generate.py --batch --n 2 --save outputs/batch.txt
  python generate.py --list-authors
        """,
    )
    parser.add_argument("--author",       type=str,   default=None)
    parser.add_argument("--blend",        nargs=2,    default=None, metavar=("A", "B"))
    parser.add_argument("--alpha",        type=float, default=0.5,  help="Blend ratio (default: 0.5)")
    parser.add_argument("--mode",         type=str,   default="word", choices=["word", "char", "line"])
    parser.add_argument("--order",        type=int,   default=2,    help="Markov order 1-3 (default: 2)")
    parser.add_argument("--lines",        type=int,   default=12,   help="Jumlah baris (default: 12)")
    parser.add_argument("--temperature",  type=float, default=1.0,  help="Kreativitas: <1 kaku, >1 liar (default: 1.0)")
    parser.add_argument("--seed",         type=int,   default=None, help="Seed untuk hasil reprodusibel")
    parser.add_argument("--beam",         action="store_true",      help="Pakai beam search")
    parser.add_argument("--beam-width",   type=int,   default=4,    dest="beam_width")
    parser.add_argument("--batch",        action="store_true",      help="Generate semua penulis")
    parser.add_argument("--n",            type=int,   default=1,    help="Puisi per penulis saat --batch")
    parser.add_argument("--min-poems",    type=int,   default=3,    dest="min_poems")
    parser.add_argument("--eval",         action="store_true",      help="Tampilkan metrik evaluasi")
    parser.add_argument("--save",         type=str,   default=None, help="Simpan output ke file")
    parser.add_argument("--rebuild",      action="store_true",      help="Rebuild semua model dari nol")
    parser.add_argument("--list-authors", action="store_true",      dest="list_authors")
    args = parser.parse_args()

    # ── Load dataset ──────────────────────────────────────────
    if RICH:
        console.rule("[bold]🌺 Puisi Indonesia Generator[/bold]")

    info("Memuat dataset...")
    try:
        df = preprocess(load_dataset())
    except FileNotFoundError as e:
        err("Dataset tidak ditemukan", str(e), "Pastikan koneksi internet aktif dan kagglehub sudah ter-install.")
    except Exception as e:
        err("Gagal memuat dataset", str(e))

    # ── Build / load library ──────────────────────────────────
    try:
        lib = get_or_build_library(args, df)
    except Exception as e:
        err("Gagal membangun model", str(e))

    # ── List authors ──────────────────────────────────────────
    if args.list_authors:
        if RICH:
            table = Table(title="Daftar Penulis", show_lines=False, header_style="bold cyan")
            table.add_column("Nama Penulis", style="white", min_width=30)
            table.add_column("Puisi", style="green", justify="right")
            for a in sorted(lib.authors):
                n = len(df[df["author"] == a])
                table.add_row(a, str(n))
            console.print(table)
        else:
            print("\nDaftar penulis:")
            for a in sorted(lib.authors):
                n = len(df[df["author"] == a])
                print(f"  {a:<35} ({n} puisi)")
        return

    outputs = []

    # ── Batch ─────────────────────────────────────────────────
    if args.batch:
        try:
            results = lib.batch_generate(n_per_author=args.n, max_lines=args.lines, temperature=args.temperature)
        except Exception as e:
            err("Batch generate gagal", str(e))
        for r in results:
            block = f"── {r['author']} (variant {r['variant']}) ──\n{r['poem']}"
            outputs.append(block)
            print_poem(block)

    # ── Blend ─────────────────────────────────────────────────
    elif args.blend:
        try:
            poem_block = lib.blend(
                args.blend[0], args.blend[1],
                alpha=args.alpha,
                max_lines=args.lines,
                temperature=args.temperature,
                seed=args.seed,
            )
        except KeyError as e:
            msg = str(e).strip("\"'")
            err("Penulis tidak ditemukan", msg)
        outputs.append(poem_block)
        print_poem(poem_block)

    # ── Single author / global ────────────────────────────────
    else:
        target = args.author or "__global__"
        gen_kwargs = dict(max_lines=args.lines, temperature=args.temperature, seed=args.seed)
        if args.beam:
            gen_kwargs = dict(beam_width=args.beam_width, max_tokens=args.lines * 8,
                              temperature=args.temperature, seed=args.seed)
        try:
            poem_block = lib.generate(target, use_beam=args.beam, **gen_kwargs)
        except KeyError as e:
            msg = str(e).strip("\"'")
            err("Penulis tidak ditemukan", msg,
                hint="Cek daftar penulis: python scripts/generate.py --list-authors")
        outputs.append(poem_block)
        print_poem(poem_block)

        if args.eval:
            try:
                model    = lib.get(target)
                ref      = df[df["author"] == target]["puisi"].tolist() if target != "__global__" else df["puisi"].tolist()
                poem_only = "\n".join(poem_block.split("\n")[1:])
                report   = evaluate(poem_only, model=model, reference_corpus=ref)
                print_report(poem_only, report)
            except Exception as e:
                info(f"Evaluasi dilewati: {e}")

    # ── Save ──────────────────────────────────────────────────
    if args.save:
        try:
            os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
            with open(args.save, "w", encoding="utf-8") as f:
                f.write("\n\n".join(outputs))
            ok(f"Output disimpan → {args.save}")
        except OSError as e:
            err("Gagal menyimpan file", str(e))


if __name__ == "__main__":
    main()
