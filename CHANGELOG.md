# Changelog

Semua perubahan penting pada project ini dicatat di sini.  
Format mengikuti [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) dan [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Planned
- Web UI interaktif dengan Gradio / Streamlit
- Integrasi IndoNLG / GPT-2 Bahasa Indonesia
- Deteksi rima berbasis fonetik (IPA)
- Visualisasi similarity map antar gaya penulis

---

## [1.2.0] — 2025-03-16

### ✨ Ditambahkan
- **Rich UI** di `scripts/generate.py` — puisi tampil dalam panel berwarna, error tampil dalam panel merah tanpa traceback
- **`--list-authors`** kini menampilkan tabel terformat dengan kolom nama dan jumlah puisi
- Fallback graceful ke plain text jika `rich` tidak ter-install

### 🔄 Diubah
- `generate.py` ditulis ulang dari scratch — hapus patch berlapis, struktur lebih bersih
- Pesan error penulis tidak ditemukan kini menjelaskan konteks dataset secara eksplisit:
  ```
  ❌ Penulis 'Chairil Anwar' tidak ditemukan dalam dataset.
     Dataset ini berisi 4.080 penulis dari komunitas puisi online,
     bukan antologi resmi — nama besar seperti Chairil Anwar atau Sapardi
     kemungkinan tidak ada.

     Mungkin maksud kamu salah satu ini?
       • Fifit Lf  • Azwan  • W.S. Rendra
  ```

### 🐛 Diperbaiki
- `requirements.txt` ditambah `rich>=13.0`

---

## [1.1.0] — 2025-03-16

### ✨ Ditambahkan
- **Fuzzy author matching** di `AuthorProfileLibrary._resolve()` — nama parsial seperti `"Rendra"` otomatis cocok ke `"W.S. Rendra"`, `"Mangku"` ke `"Mangku Langit Jingga"`
- Konfirmasi resolusi dicetak ke terminal: `🔍 'Rendra' → 'W.S. Rendra'`

### 🔄 Diubah
- `blend()` dan `generate()` kini menampilkan nama yang sudah di-resolve pada label output, bukan nama input mentah

### 🐛 Diperbaiki
- **`loader.py`**: ganti `KaggleDatasetAdapter.PANDAS` dengan `kagglehub.dataset_download()` + `pd.read_csv()` — fix error `Unsupported file extension: ''`
- **`loader.py`**: tambah `_clean_author()` — strip prefix `"Oleh "`, `"Puisi "`, `"By "` dari kolom author. Contoh: `"Oleh Fifit Lf"` → `"Fifit Lf"`, `"Puisi Siti Halimah"` → `"Siti Halimah"`
- **`markov_engine.py`**: ganti `str(list(k))` → `json.dumps(list(k))` saat serialisasi chain key — fix `JSONDecodeError` saat load model karena single-quote tidak valid di JSON

---

## [1.0.0] — 2025-03-16

### ✨ Ditambahkan
- **`MarkovModel`** — N-gram Markov chain dengan 3 mode tokenisasi:
  - `word` : token per kata dengan marker `<BOS>`, `<EOS>`, `<NL>`
  - `char` : token per karakter — menghasilkan kata-kata baru bergaya puisi
  - `line` : token per baris utuh — recombinasi baris dari puisi asli
- **Temperature sampling** — kontrol kreativitas generasi
- **Beam Search** (`beam_generate`) — pilih jalur dengan log-probability tertinggi dari N kandidat
- **`StyleBlender`** — interpolasi matematis chain dua penulis dengan parameter `alpha`. Contoh: blend `"Fifit Lf"` (60%) + `"Mangku Langit Jingga"` (40%)
- **`AuthorProfileLibrary`** — manajemen model per penulis:
  - `build_all()` : latih satu model per penulis (filter `min_poems`)
  - `build_global()` : model dari seluruh 6.696 puisi
  - `blend()` : campur dua penulis dengan satu perintah
  - `batch_generate()` : generate massal ke DataFrame / CSV
  - `save()` / `load()` : persistensi ke direktori JSON tanpa re-training
- **`evaluator.py`** — 5 metrik kualitatif per puisi: TTR, rhyme density, repetition score, perplexity, vocab overlap
- **`scripts/generate.py`** — CLI lengkap: `--author`, `--blend`, `--batch`, `--beam`, `--eval`, `--save`, `--list-authors`
- **`notebooks/generation_lab.ipynb`** — notebook 9 bagian end-to-end
- **`loader.py`** — integrasi KaggleHub + preprocessing Unicode

### 🏗️ Infrastruktur
- Struktur direktori: `src/`, `scripts/`, `notebooks/`, `outputs/`, `data/`
- `.gitignore` untuk Python, Jupyter, dataset, OS artifacts
- `requirements.txt`: `kagglehub`, `pandas`, `rich`

---

[Unreleased]: https://github.com/yingtze/puisi-indonesia-markov/compare/v1.2.0...HEAD
[1.2.0]: https://github.com/yingtze/puisi-indonesia-markov/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/yingtze/puisi-indonesia-markov/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/yingtze/puisi-indonesia-markov/releases/tag/v1.0.0
