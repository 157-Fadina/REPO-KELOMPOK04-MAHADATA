# Dashboard Deteksi Fraud Kartu Kredit — Kelompok 04

Aplikasi Streamlit untuk mendemonstrasikan hasil klasifikasi transaksi kartu kredit menggunakan **Improved Random Forest** pada pipeline PySpark Kelompok 04.


## Isi dashboard

- KPI Recall, F1-Score, ROC-AUC, dan Precision.
- Pengatur threshold probabilitas fraud.
- Ringkasan alert: TP, FP, dan FN.
- Feature Importance (15 fitur teratas; tanpa label kategori).
- Distribusi hasil prediksi dan skor probabilitas.
- Confusion Matrix.
- Fraud Alert Queue dengan filter dan unduhan CSV.
- Perbandingan distribusi Amount berdasarkan label aktual.

## Struktur repositori

```text
Kelompok04_Dashboard Streamlit/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
└── data/
    ├── README.md
    └── dashboard_data.zip  
```
