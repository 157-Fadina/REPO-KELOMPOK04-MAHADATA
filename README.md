# Penerapan Pipeline PySpark untuk Klasifikasi Penipuan Transaksi Kartu Kredit Menggunakan Algoritma Random Forest

Tugas Besar Mahadata (IF25-40402) — Program Studi Teknik Informatika, Institut Teknologi Sumatera.  
Kelompok 04 — Dosen pengampu: Meida Cahyo Untoro, S.Kom., M.Kom.

## 1. Ringkasan

Proyek ini menyelesaikan permasalahan ketidakseimbangan kelas ekstrem (`0,17%` kasus penipuan) dan tingginya alarm palsu (*False Positive*) dalam deteksi penipuan transaksi kartu kredit yang membebani investigasi manual bank. Data yang digunakan adalah dataset publik *Credit Card Fraud Detection* dari ULB Machine Learning Group (Kaggle) yang mencakup `284.807` transaksi selama 48 jam (`492` kasus penipuan dan `284.315` transaksi sah) dengan `30` fitur numerik (`Time`, `Amount`, dan komponen PCA `V1–V28`). Pendekatan yang diterapkan berupa *end-to-end batch pipeline* pada **Apache Spark (PySpark MLlib)** yang mengintegrasikan simulasi penyimpanan lokal MongoDB (prinsip CP), pemfilteran berkas metadata partisi, ekstraksi variabel waktu (`Hour` dan `HourOfDay`), penggabungan vektor fitur melalui `VectorAssembler`, skema *stratified split* `80:20` anti-*data leakage* (`SEED = 42`), serta klasifikasi menggunakan algoritma **Random Forest** berbobot kelas (`classWeight = 302,89`) yang dikalibrasi ambang batas probabilitasnya. Hasil pengujian menunjukkan capaian **ROC-AUC uji sebesar `0,9767`** (melampaui target `≥ 0,97`), sedangkan kalibrasi ambang batas dari `0,5` ke `0,8` berhasil **menekan alarm palsu (*False Positive*) sebesar `90,4%`** (turun dari `94` menjadi `9` transaksi salah blokir) dan meningkatkan **F1-Score dari `0,6036` menjadi `0,8432`** serta **Precision dari `0,4689` menjadi `0,8966`**.

## 2. Anggota dan Peran

| Nama | NIM | Peran | Akun Git |
|------|-----|-------|----------|
| Fadina Mustika Ratnaningsih | 123140157 | Data Engineer (Ingesti, penyimpanan, dan pembersihan data) | [157-Fadina](https://github.com/157-Fadina) |
| Firman H Gultom | 123140171 | Koordinator dan Etika (Manajemen proyek, tata kelola, dan privasi data) | [Atika-Adelia](https://github.com/Atika-Adelia) |
| Atika Adelia | 123140172 | Analis dan Model (Arsitektur MLlib, tuning, dan metrik evaluasi) | [Firmanhg](https://github.com/Firmanhg)|
| Najwa Syahirah Rosyan | 123140178 | Visualisasi dan Kinerja (Rancangan dasbor, pemantauan memori, dan waktu eksekusi) | [syaheera90s](https://github.com/syaheera90s) |

## 3. Arsitektur Pipeline

Alur pemrosesan dirancang secara *end-to-end* dengan memanfaatkan eksekusi *lazy evaluation* Apache Spark sehingga komputasi fisik di memori ditunda hingga perintah *action* pelatihan dan inferensi dijalankan:

1. **Ingesti**: Memuat dataset transaksi kartu kredit berformat CSV (`284.807` baris × `31` kolom) secara *batch* menggunakan *PySpark Batch Reader* dengan inferensi skema otomatis serta mengecualikan berkas metadata `_meta/commit_log.json` agar terhindar dari anomali baris *null*.
2. **Penyimpanan**: Menyusun lapisan penyimpanan menggunakan arsitektur simulasi lokal MongoDB berbasis prinsip *Consistency* dan *Partition Tolerance* (CP) dari Teorema CAP untuk menjaga integritas catatan transaksi finansial.
3. **Pemrosesan**: Mengolah data melalui *Spark DataFrame* dengan menurunkan fitur temporal (`Hour` dan `HourOfDay` dari kolom `Time`), mempertahankan nilai pencilan tanpa *feature scaling* karena sifat pohon keputusan yang invarian terhadap skala, lalu menggabungkan `31` fitur menjadi vektor tunggal melalui `VectorAssembler`.
4. **Analitik dan ML**: Membagi data secara terstratifikasi `80:20` (`226.981` data latih dan `56.745` data uji) sebelum menghitung bobot kelas (`302,89`) untuk mencegah *data leakage*, melatih `RandomForestClassifier` pada PySpark MLlib, dan melakukan kalibrasi ambang batas probabilitas (`0,5` ke `0,8`).
5. **Visualisasi**: Menyajikan metrik evaluasi model, kontribusi fitur dominan (`V14`, `V10`, `V11`, `V12`, dan `V4`), simulasi penggeseran ambang probabilitas (*threshold slider*), serta daftar antrean investigasi prioritas (*Fraud Alert Queue*) pada rancangan dasbor KPI.

| Tahap | Teknologi | Berkas utama |
|-------|-----------|--------------|
| Ingesti | PySpark Batch Reader (`SparkSession`) | `src/ingest/ingest_data.py` |
| Penyimpanan | Simulasi Lokal MongoDB (Prinsip CAP: CP) | `config/pipeline_config.yaml` |
| Pemrosesan | Spark DataFrame & `VectorAssembler` | `src/processing/preprocess.py` |
| Analitik dan ML | PySpark MLlib (`RandomForestClassifier`) | `src/modeling/train_evaluate.py` |
| Visualisasi | Dasbor KPI & Simulasi *Fraud Alert Queue* | `src/dashboard/app.py` |

## 4. Data

- **Sumber**: *Credit Card Fraud Detection* — ULB Machine Learning Group (Université Libre de Bruxelles), diakses melalui Kaggle (`https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud`), tahun akses 2026.
- **Lisensi atau izin**: Open Data Commons Database License (DbCL) v1.0 (terbuka untuk keperluan akademik dan penelitian).
- **Ukuran dan format**: `284.807` baris × `31` kolom (`284.315` transaksi sah dan `492` transaksi penipuan dengan rasio `0,17%`), ukuran berkas sekitar `150 MB` dalam format CSV (`creditcard.csv`).
- **Cara memperoleh data**: Diunduh melalui skrip `bash scripts/get_data.sh` ke direktori data lokal yang diabaikan oleh `.gitignore`. Berkas data mentah berukuran besar (`~150 MB`) tidak disimpan di dalam repositori Git; repositori hanya menyertakan sampel ringkas pada `data/sample/` untuk pengujian cepat.
- **Data pribadi**: Ya, dataset berasal dari transaksi kartu kredit riil pemegang kartu Eropa pada September 2013, tetapi seluruh identitas nasabah dan atribut sensitif telah dianonimisasi menggunakan transformasi *Principal Component Analysis* (PCA) menjadi `28` fitur numerik (`V1`–`V28`). Hanya kolom `Time` (selisih detik dari transaksi pertama), `Amount` (nominal transaksi), dan label biner `Class` (`0` = sah, `1` = penipuan) yang dipertahankan dalam bentuk asli.

## 5. Dashboard Streamlit

Dashboard hasil implementasi proyek dapat diakses secara publik melalui tautan berikut:

[Buka Dashboard Deteksi Fraud Kartu Kredit – Kelompok 04](https://repo-kelompok04-mahadata-vycnapa2hgse3tdpqpvyfx.streamlit.app/) 

Dashboard ini dikembangkan menggunakan Streamlit untuk menampilkan hasil klasifikasi model Improved Random Forest, meliputi metrik evaluasi, simulasi pengaturan threshold, visualisasi Feature Importance, distribusi probabilitas, confusion matrix, serta Fraud Alert Queue.

Catatan: Dashboard menggunakan hasil prediksi pada data uji yang telah diekspor dari pipeline dan belum merupakan sistem deteksi transaksi secara real-time.

## 6. Lingkungan dan Versi

| Komponen | Versi |
|----------|-------|
| Sistem operasi | Ubuntu 22.04 LTS (Google Colaboratory) / macOS |
| Python | 3.10+ (Google Colaboratory) / 3.14 (lokal) |
| Apache Spark | 3.5.x (`pyspark`) |
| Pustaka lain | lihat `requirements.txt` (`pyspark`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`) |
