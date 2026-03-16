# 🌺 Puisi Indonesia — Markov Chain Generator

> *Mesin penyair digital — lahirkan bait baru dari jejak para penulis.*

Generator puisi berbasis **Markov Chain N-gram** yang dilatih pada [dataset Puisi Indonesia (Kaggle)](https://www.kaggle.com/datasets/ilhamfp31/puisi-indonesia) — **6.696 puisi** dari **4.080 penulis** komunitas puisi online Indonesia.

---

## ✨ Fitur Utama

| Fitur | Keterangan |
|---|---|
| **3 Mode Tokenisasi** | `word` (per kata) · `char` (per karakter, surrealis) · `line` (per baris) |
| **Markov Order 1–3** | Order rendah = bebas/puitis, order tinggi = mirip gaya asli |
| **Temperature Sampling** | `< 1.0` deterministik · `> 1.0` eksperimental |
| **Beam Search** | Pilih jalur terbaik berdasarkan log-probability |
| **Style Blending** | Interpolasi matematis chain dua penulis (`alpha` 0.0–1.0) |
| **Author Library** | Simpan/load model per penulis ke disk tanpa re-training |
| **Batch Generate** | Generate massal semua penulis → ekspor CSV |
| **Evaluasi Otomatis** | TTR · rhyme density · repetition score · perplexity · vocab overlap |
| **CLI + Rich UI** | Output berwarna dengan panel, tabel, dan pesan error yang jelas |

---

## 📁 Struktur Direktori

```
puisi-indonesia-markov/
├── src/
│   ├── markov_engine.py      # Core engine: model, beam search, style blender
│   ├── author_profiles.py    # Library per-penulis + batch generate
│   ├── evaluator.py          # 5 metrik evaluasi kualitatif
│   └── loader.py             # KaggleHub loader + preprocessing
├── notebooks/
│   └── generation_lab.ipynb  # Notebook eksplorasi 9 bagian
├── scripts/
│   └── generate.py           # CLI one-liner dengan Rich UI
├── outputs/                  # Hasil generate & model tersimpan
├── data/                     # (lokal saja, tidak di-commit)
├── requirements.txt
├── CHANGELOG.md
└── README.md
```

---

## 🚀 Quickstart

```bash
git clone https://github.com/yingtze/puisi-indonesia-markov.git
cd puisi-indonesia-markov
pip install -r requirements.txt

# Pertama kali: build model (±1–2 menit, tersimpan di outputs/models/)
python3 scripts/generate.py --author "Fifit Lf" --lines 10
```

---

## 🖥️ Penggunaan CLI

```bash
# Generate gaya satu penulis
python3 scripts/generate.py --author "Fifit Lf" --lines 10

# Nama parsial juga bisa (fuzzy match)
python3 scripts/generate.py --author "Rendra" --lines 10

# Blend dua penulis (60% A, 40% B)
python3 scripts/generate.py --blend "Azwan" "Mangku Langit Jingga" --alpha 0.6

# Mode karakter — surrealis, hasilkan kata-kata baru
python3 scripts/generate.py --author "Siti Halimah" --mode char --temperature 0.9

# Beam search (lebih terstruktur)
python3 scripts/generate.py --author "W.S. Rendra" --beam --beam-width 5

# Temperature tinggi = lebih eksperimental
python3 scripts/generate.py --author "Azwan" --temperature 1.5 --lines 12

# Generate semua penulis → simpan ke file
python3 scripts/generate.py --batch --n 1 --save outputs/batch.txt

# Lihat daftar penulis yang tersedia
python3 scripts/generate.py --list-authors

# Dengan evaluasi metrik
python3 scripts/generate.py --author "Fifit Lf" --eval
```

---

## 🧪 Contoh Output

> Output di bawah dihasilkan dari baris-baris nyata dalam dataset (Markov order=2).

**`--author "Fifit Lf" --lines 8`**
```
── Fifit Lf ──────────────────────────
Tanpa harus kau tau
Namun andai hati bisa memilih
Jeritan hati
Menjadi anakmu adalah suatu anugerah
Aku ini siapamu?
Mekar di taman hati
Setiap kali pagi
Menyelinap di dalam kalbu
```

**`--author "Azwan" --lines 8`**
```
── Azwan ─────────────────────────────
Hanya angin menemani
Kalau bisa, lupa ingatan
Pepohonan hangus terbakar
Lagi ku langkahkan kaki
Daratan tenggelam
Bukan lelah menunggu
Lebih baikkah dirimu?
Mulai kesemutan
```

**`--author "W.S. Rendra" --lines 8`**
```
── W.S. Rendra ───────────────────────
Aku tulis sajak ini di bulan gelap raja-raja.
dan ungkapan diri ditekan
Anjing menjenguk keranjang sampah.
kemerdekaan berpolitik harus dibatasi.
bila tidak ke dunia majikan?
Dan sekarang: daftar logaritma!
pelukan ini apa artinya…..
yang peralatannya tidak berasal dari lingkungan.
```

**`--blend "Fifit Lf" "Mangku Langit Jingga" --alpha 0.6`**
```
── Blend: Fifit Lf (60%) + Mangku Langit Jingga (40%) ───
Dalam sujud panjangmu
Di mana ku melangkah terasa mudah
Datang menghampiri
Dalam menghadapi gelombang kehidupan
Tinggal di hatimu?
Antara cinta dan tatapmu yang biasa
```

---

## 📊 Statistik Dataset

| Metrik | Nilai |
|---|---|
| Total puisi | 6.696 |
| Total penulis | 4.080 |
| Rata-rata puisi per penulis | 1,6 |
| Penulis paling produktif | NN (40 puisi) |
| Penulis dengan puisi terbanyak ke-2 | Fifit Lf (38 puisi) |

**Top 10 penulis paling produktif:**
```
NN                    40 puisi
Fifit Lf              38 puisi
Siti Halimah          34 puisi
Mangku Langit Jingga  27 puisi
Azwan                 27 puisi
Testy Dwi D           23 puisi
Syukur Budiardjo      23 puisi
Imam Aris Sugianto    23 puisi
Fajar Sany            23 puisi
Rainy Zikri           22 puisi
```

> **Catatan:** Dataset ini berasal dari komunitas puisi online Indonesia — bukan antologi resmi.
> Nama-nama seperti Chairil Anwar atau Sapardi Djoko Damono tidak tersedia, kecuali W.S. Rendra (11 puisi).

---

## 📦 Dependencies

```
kagglehub        # download dataset dari Kaggle
pandas >= 2.0    # manipulasi DataFrame
rich >= 13.0     # CLI output berwarna + error handling
```

Tidak ada dependensi ML berat. Cocok dijalankan di laptop manapun.

---

## 🛠️ Python API

```python
from src.markov_engine import MarkovModel, StyleBlender
from src.author_profiles import AuthorProfileLibrary
from src.loader import load_dataset, preprocess

df = preprocess(load_dataset())

# Satu penulis
corpus = df[df['author'] == 'Fifit Lf']['puisi'].tolist()
model  = MarkovModel(order=2, mode='word').train(corpus)
print(model.generate(max_lines=10, temperature=1.0))

# Blend dua penulis
model_b = MarkovModel(order=2).train(df[df['author'] == 'Azwan']['puisi'].tolist())
blend   = StyleBlender(model, model_b, alpha=0.6)
print(blend.generate(max_lines=10))

# Library per-penulis — simpan & load tanpa re-training
lib = AuthorProfileLibrary(order=2).build_all(df, min_poems=5)
lib.save('outputs/models')

lib2 = AuthorProfileLibrary.load('outputs/models')
print(lib2.generate('W.S. Rendra', max_lines=10))
```

---

## 🗺️ Roadmap

- [ ] Web UI interaktif (Gradio / Streamlit)
- [ ] Integrasi model bahasa Indonesia (IndoNLG / GPT-2)
- [ ] Deteksi rima berbasis fonetik
- [ ] Visualisasi similarity map antar penulis

---

## 📜 Dataset

[ilhamfp31/puisi-indonesia](https://www.kaggle.com/datasets/ilhamfp31/puisi-indonesia) — kolom: `puisi` · `title` · `author` · `puisi_with_header`

---

## 🤝 Kontribusi

Pull request disambut! Buka issue untuk perubahan besar. Lihat [CHANGELOG.md](CHANGELOG.md) untuk riwayat versi.

---

## 📄 Lisensi

MIT License — bebas digunakan untuk riset, edukasi, dan eksperimen kreatif.
