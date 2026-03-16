"""
loader.py - Load & preprocessing dataset Puisi Indonesia
"""
import os
import re
import unicodedata
import pandas as pd


def load_dataset() -> pd.DataFrame:
    try:
        import kagglehub
        path = kagglehub.dataset_download("ilhamfp31/puisi-indonesia")
        print(f"📂 Dataset path: {path}")

        csv_files = [f for f in os.listdir(path) if f.endswith(".csv")]
        if not csv_files:
            raise FileNotFoundError(f"Tidak ada .csv di {path}. Isi: {os.listdir(path)}")

        target = "puisi.csv" if "puisi.csv" in csv_files else csv_files[0]
        filepath = os.path.join(path, target)
        print(f"📄 Membaca: {target}")

        df = pd.read_csv(filepath)
        print(f"✅ Dataset loaded: {len(df)} baris")
        return df

    except ImportError:
        print("❌ Install dulu: pip install kagglehub")
        raise
    except Exception as e:
        print(f"❌ {e}")
        raise


def _clean_author(name: str) -> str:
    """
    Normalisasi nama penulis:
    - Hapus prefix: 'Oleh ', 'Puisi ', 'By ', 'oleh ', dll
    - Hapus prefix 'Puisi <NamaPenulis>' → '<NamaPenulis>'
    - Title-case, strip spasi
    """
    if not isinstance(name, str):
        return "Unknown"
    name = unicodedata.normalize("NFKC", name).strip()
    # Hapus prefix umum (case-insensitive)
    name = re.sub(r"(?i)^(oleh|puisi|by|karya)\s+", "", name).strip()
    # Hapus karakter aneh di awal/akhir
    name = re.sub(r"^[^a-zA-Z]+|[^a-zA-Z.'\s]+$", "", name).strip()
    return name if name else "Unknown"


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    col_lower = {c.lower(): c for c in df.columns}
    remap = {col_lower[t]: t for t in ["puisi", "title", "author", "puisi_with_header"] if t in col_lower}
    df.rename(columns=remap, inplace=True)

    for col in ["puisi", "title", "author"]:
        if col not in df.columns:
            df[col] = ""

    def clean_text(t):
        if not isinstance(t, str):
            return ""
        t = unicodedata.normalize("NFKC", t)
        lines = [l.strip() for l in t.split("\n")]
        return "\n".join(l for l in lines if l).strip()

    df["puisi"]  = df["puisi"].apply(clean_text)
    df["title"]  = df["title"].apply(lambda x: str(x).strip())
    df["author"] = df["author"].apply(_clean_author)

    # Hapus baris tanpa penulis valid atau puisi terlalu pendek
    df = df[df["puisi"].str.len() > 10]
    df = df[df["author"] != "Unknown"]
    df = df.reset_index(drop=True)

    print(f"✅ Preprocessed: {len(df)} puisi | {df['author'].nunique()} penulis")
    print(f"   Contoh nama penulis: {df['author'].value_counts().head(5).index.tolist()}")
    return df
