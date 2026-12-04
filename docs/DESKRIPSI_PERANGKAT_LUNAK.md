# Deskripsi perangkat lunak: semg-pp-ml

Versi Bahasa Inggris: [SOFTWARE_DESCRIPTION.md](SOFTWARE_DESCRIPTION.md)

## 1. Identifikasi

| Item | Nilai |
|---|---|
| Nama | semg-pp-ml (platform pra-pemrosesan sEMG dan pembelajaran mesin) |
| Versi | 0.2.0 (dari `pyproject.toml`); gunakan hash commit rilis yang didaftarkan |
| Jenis | Paket Python dengan alat baris perintah (`semg`), aplikasi web Streamlit, dan REST API opsional |
| Tujuan | Memproses sinyal sEMG, membentuk jendela, melatih dan mengevaluasi pengklasifikasi gestur, dan mengekspor model kecil untuk mikrokontroler |
| Bagian dari | Penelitian tesis "Machine Learning-Based sEMG Finger-Palm Gesture Classification for One-Handed Mixed Reality Text Input" (Universiti Teknikal Malaysia Melaka) |
| Bahasa | Python 3.10 atau lebih baru |
| Repositori | https://github.com/meizano/semg-pp-ml |
| Pemegang hak cipta | Meizano |
| Tahun | 2026 |
| Lisensi | Akan disediakan kemudian |

## 2. Fungsi

1. **Pemuatan data.** Membaca dua jenis rekaman:
   - Berkas `.mat` NinaPro DB8 (format MATLAB 5), dengan kanal EMG, stimulus, dan glove.
   - Folder CSV sesi yang diekspor oleh `semg-acquisition`, dengan pelabelan menurut fase protokol, pemotongan tepi fase, dan penghapusan sampel transisi.
2. **Pra-pemrosesan.** Filter Butterworth, Kalman, Butterworth-Kalman gabungan, VMD, wavelet, dan notch (offline), serta rantai filter kausal "deployable" (high-pass 20 Hz, notch 50 Hz, low-pass 150 Hz) yang cocok dengan firmware di `semg-device`. Metrik sinyal (SNR, PSD, RMSE) dan cache di disk.
3. **Pembentukan jendela dan pembagian data.** Jendela geser (NinaPro: 400 sampel, tumpang tindih 100; akuisisi: 200 sampel, langkah 100). Pembagian menurut repetisi, sehingga jendela yang tumpang tindih dari satu rekaman tidak melewati batas latih/uji. Scaler hanya dipasang pada data latih.
4. **Model.** Klasik (SVM, random forest, k-NN, LDA, naive Bayes), pembelajaran dalam (CNN, LSTM, GRU, transformer, TCN), model graf, dan model kecil untuk perangkat:
   - Model A, `tiny_feature_mlp`: 30 fitur per jendela (MAV, RMS, WL, ZC, SSC untuk enam kanal) masuk ke jaringan 32-16.
   - Model B, `tiny_cnn`: jaringan konvolusi satu dimensi kecil pada jendela 200 x 6.
5. **Eksperimen.** Satu kali jalan (`semg train`) dan pencarian kisi (`semg grid`) atas pra-pemrosesan dan model, dengan hasil JSON, model, grafik, dan CSV ringkasan.
6. **Ekspor untuk perangkat.** `semg export-tinyml` melatih model kecil dan menulis model TensorFlow Lite int8 serta header C (`model_data.h`, `preproc_params.h`, `test_vectors.h`), dengan laporan akurasi. Laporan menyatakan apakah akurasi int8 berada dalam 2 poin persentase dari model float.
7. **Augmentasi.** Augmentasi jendela yang mempertahankan label, dan generator sEMG sintetis.
8. **Antarmuka.** Alat baris perintah, aplikasi Streamlit (pemeriksaan data, laboratorium pra-pemrosesan, pelatihan, pencarian kisi, ekspor TinyML), dan backend FastAPI opsional dengan login JWT.

## 3. Komponen

| Path | Isi |
|---|---|
| `src/semg_pp_ml/cli.py` | Perintah `semg`: train, grid, export-tinyml, check-data, info, init-config, augment |
| `src/semg_pp_ml/config/` | Model konfigurasi (pydantic), pemuatan YAML, penimpaan `--set` |
| `src/semg_pp_ml/data/` | Pemuatan `.mat` dan CSV, pelabelan, pembentukan jendela, pembagian data |
| `src/semg_pp_ml/preprocessing/` | Filter, rantai deployable, Kalman, cache, metrik |
| `src/semg_pp_ml/models/` | Model klasik, dalam, transformer, graf, dan model kecil; registri |
| `src/semg_pp_ml/experiments/` | Satu kali jalan, pencarian kisi, berkas hasil |
| `src/semg_pp_ml/export/` | Ekspor TinyML (ONNX, TFLite int8, header, laporan) |
| `src/semg_pp_ml/augmentation/` | Augmentasi dan data sintetis |
| `src/semg_pp_ml/api/` | Backend REST opsional |
| `app.py`, `pages/` | Aplikasi web Streamlit |
| `config/` | Konfigurasi bawaan dan definisi pencarian kisi |
| `tests/` | Suite pytest (103 uji pada eksekusi terakhir) |
| `docs/` | Dokumentasi pengguna |

## 4. Masukan dan keluaran

- **Masukan:** folder NinaPro DB8 (berkas `S<subjek>_*.mat`, subfolder `train` dan `evaluation`); atau folder berkas CSV akuisisi dari `semg-acquisition`; konfigurasi YAML.
- **Keluaran:** folder `outputs/` (atau `--output`): berkas JSON hasil per jalan, berkas model (`.pkl` atau `.pt`), grafik, CSV ringkasan pencarian kisi. Folder ekspor TinyML berisi `.tflite`, tiga header C, `report.md`, dan `report.json`.

## 5. Teknologi dan dependensi

- Python 3.10+; numpy, scipy, pandas, scikit-learn, PyWavelets, vmdpy, pydantic (inti).
- Ekstra opsional: `dl` (PyTorch), `ui` (Streamlit, Plotly), `api` (FastAPI, SQLAlchemy), `dev` (pytest, ruff).
- Ekspor TinyML: ONNX, onnx2tf, TensorFlow (untuk konverter TFLite), tf-keras.

## 6. Status dan verifikasi

| Item | Status |
|---|---|
| Uji unit dan integrasi | 103 lulus (suite lengkap, eksekusi terakhir) |
| Uji golden terhadap filter C++ di `semg-device` | Lulus (filter dan fitur, Kalman nonaktif dan aktif) |
| NinaPro DB8, subjek 1–10, `tiny_cnn`, masukan mentah | Akurasi uji A3 66,10 % (baseline; bukan hasil akhir) |
| Ekspor TinyML pada data sintetis | Lulus pemeriksaan int8 2 poin (hanya data sintetis) |
| Ekspor TinyML pada rekaman nyata | **Belum dilakukan.** Belum ada rekaman akuisisi nyata. |

## 7. Batasan

- Hasil NinaPro adalah baseline dengan satu model dan tanpa pencarian kisi.
- Pemeriksaan akurasi model kecil belum dijalankan pada rekaman nyata.
- Pemuat NinaPro membaca berkas MATLAB 5; berkas HDF5 (v7.3) dilewati dengan pesan.
- Filter deployable memerlukan laju sampling di atas 300 Hz.

## 8. Pengarang dan pengembangan

- Ditulis oleh penulis proyek dengan bantuan AI (Claude, oleh Anthropic). Penulis meninjau kode dan uji. Riwayat git adalah catatan resmi.
- Pemegang hak cipta: Meizano. Tahun: 2026.

## 9. Perangkat lunak terkait

- `semg-device`: firmware dan pustaka filter bersama; uji golden mengompilasi header-nya.
- `semg-acquisition`: merekam sesi yang dipakai paket ini untuk pelatihan.
