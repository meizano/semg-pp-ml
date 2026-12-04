# Manual pengguna: semg-pp-ml

Versi Bahasa Inggris: [USER_MANUAL.md](USER_MANUAL.md)

Panduan langkah demi langkah untuk memasang paket, menjalankan eksperimen, dan mengekspor model untuk perangkat. Referensi lengkap ada di halaman lain folder ini (lihat bagian 9).

## 1. Pemasangan

Memerlukan Python 3.10 atau lebih baru.

```bash
git clone https://github.com/meizano/semg-pp-ml.git
cd semg-pp-ml
python -m venv .venv
# Windows PowerShell:  .\.venv\Scripts\Activate.ps1
# macOS / Linux:       source .venv/bin/activate
pip install -e ".[dl,ui]"
```

Pilih ekstra sesuai kebutuhan: `dl` (PyTorch, diperlukan untuk model dalam dan model kecil), `ui` (aplikasi Streamlit), `api` (backend REST), `dev` (uji). Untuk ekspor TinyML, pasang juga `onnx2tf`, `onnx_graphsurgeon`, `onnxsim`, `tf-keras`, dan TensorFlow.

Periksa pemasangan:

```bash
semg info
```

## 2. Siapkan data

Ada dua jenis data yang didukung.

**NinaPro DB8.** Letakkan berkas `.mat` dalam dua folder di bawah satu akar:

```
<akar>/train/       S1_E1_A1.mat, S1_E1_A2.mat, ...
<akar>/evaluation/  S1_E1_A3.mat, ...
```

Periksa folder sebelum pelatihan:

```bash
semg check-data --data-dir <akar>
```

**Rekaman akuisisi** dari `semg-acquisition`: folder berkas CSV sesi. `check-data` hanya memeriksa folder NinaPro; folder akuisisi diperiksa saat pelatihan dimulai, dan pesan kesalahan menyebut masalah apa pun.

## 3. Latih satu model

NinaPro:

```bash
semg train --dataset ninapro --data-dir <akar> --prep raw --model tiny_cnn --epochs 30
```

Rekaman akuisisi:

```bash
semg train --dataset acquisition --data-dir <folder csv> --prep deployable --model svm
```

Hasil masuk ke `outputs/` (dapat diubah dengan `--output`): berkas JSON berisi akurasi, F1, presisi, recall, latensi, dan konfigurasi yang dipakai.

Opsi berguna:

- `--prep`: `raw`, `deployable`, atau `deployable_kalman` untuk data akuisisi; filter apa pun dalam daftar untuk NinaPro.
- `--model`: misalnya `svm`, `rf`, `cnn1d`, `tiny_feature_mlp`, `tiny_cnn`. Daftar lengkap ada di [Model](models.md).
- `--epochs`, `--batch-size`: hanya model dalam.
- `--no-save`, `--no-viz`: lewati penyimpanan model atau grafik.
- `--set kunci=nilai`: timpa nilai konfigurasi apa pun, misalnya `--set dataset.subjects=[1,2]`.

## 4. Jalankan pencarian kisi

```bash
semg grid --grid-config config/grid_search.yaml --preps raw deployable --models svm rf
```

Menulis `grid_search_summary.csv` di folder keluaran.

## 5. Ekspor model untuk perangkat

Ekspor melatih model kecil pada rekaman akuisisi dan menulis berkas yang dipakai firmware.

```bash
semg export-tinyml --data-dir <folder csv> --model tiny_feature_mlp --prep deployable --output outputs
```

- `--model tiny_feature_mlp` (Model A, 30 fitur) atau `tiny_cnn` (Model B, jendela 200 x 6).
- `--prep deployable` (wajib untuk Model A) atau `deployable_kalman` (menambahkan langkah Kalman opsional; firmware harus mengaktifkannya).
- `--test-vectors N`: jumlah jendela uji yang ditulis ke `test_vectors.h`.

Folder keluaran `outputs/export_<model>_<prep>/`:

| Berkas | Kegunaan |
|---|---|
| `model_data.h` | Model int8 sebagai larik C, untuk firmware |
| `preproc_params.h` | Laju sampling, jendela, koefisien filter, scaler, kuantisasi, peta kelas-ke-tombol |
| `test_vectors.h` | Masukan dan keluaran yang diharapkan untuk memeriksa chip |
| `report.md`, `report.json` | Akurasi (float dan int8), ukuran, MAC |
| `*.tflite` | Berkas model |

Perintah mencetak `PASS` jika akurasi int8 berada dalam 2 poin persentase dari akurasi float, dan keluar dengan kode 1 jika `FAIL`. Gunakan laporan hanya setelah lulus pada rekaman nyata. Jalankan pada data sintetis menunjukkan pipeline berfungsi, bukan akurasinya.

## 6. Aplikasi web

```bash
streamlit run app.py
```

Halaman: pemeriksaan data, laboratorium pra-pemrosesan, pelatihan, pencarian kisi, hasil tersimpan, dan ekspor TinyML. Halaman Ekspor TinyML menerima folder berkas CSV akuisisi dan menjalankan ekspor yang sama dengan baris perintah.

## 7. Jalankan uji

```bash
pip install -e ".[dl,dev]"
pytest
```

Yang diharapkan: semua uji lulus (uji golden dilewati jika g++ tidak terpasang, dan gagal hanya jika keluaran C++ berbeda dari Python lebih dari 1e-4).

## 8. Pemecahan masalah

| Masalah | Yang harus dilakukan |
|---|---|
| `Dataset folder not found` | Periksa `--data-dir`. Untuk NinaPro harus berisi folder `train` dan `evaluation`. |
| `repetition ... cannot be held out` | Data akuisisi hanya memiliki satu repetisi. Rekam minimal dua. |
| Galat `Unknown key` | Kunci konfigurasi salah eja. Galat menyebut kuncinya. |
| Galat laju sampling pada filter deployable | Data akuisisi harus di atas 300 Hz (1000 Hz untuk perangkat). |
| Galat bentuk masukan `tiny_feature_mlp` | Gunakan `semg export-tinyml` atau `--dataset acquisition --prep deployable`; model menerima vektor fitur, bukan jendela. |
| Ekspor gagal pada langkah ONNX atau TFLite | Pastikan `onnx2tf`, `tf-keras`, dan TensorFlow terpasang di lingkungan Python yang sama. |
| Berkas NinaPro dilewati | Berkas format MATLAB 7.3 (HDF5) tidak dibaca. Log mencetak `[SKIP]`. |

## 9. Dokumentasi lain

- [Memulai](getting-started.md), [Cara kerja](how-it-works.md), [Referensi CLI](cli.md), [Konfigurasi](configuration.md)
- [Data](data.md), [Model](models.md), [Pencarian kisi](grid-search.md), [Hasil](outputs.md)
- [Pra-pemrosesan deployable](deployable.md), [Ekspor TinyML](tinyml_export.md), [Benchmark NinaPro](ninapro_benchmark.md)
- [Pemecahan masalah](troubleshooting.md), [Panduan Windows](windows_guide.md)
