# Segmentasi Nasabah Kartu Kredit dengan K-Means dan Hierarchical Clustering (Ward)

Final Project Data Mining dan Visualisasi, Departemen Statistika, Institut Teknologi Sepuluh Nopember.

Data: *Credit Card Dataset for Clustering* (Kaggle, lisensi CC0), 8.950 nasabah dengan 17 fitur perilaku.

## Isi repositori

| File | Fungsi |
|---|---|
| `app.py` | Aplikasi Streamlit (6 tab: data dan EDA, preprocessing dan PCA, evaluasi dan pemilihan k, profil segmen, K-Means vs Hierarchical, simulasi nasabah baru) |
| `requirements.txt` | Versi library yang dipakai (Python 3.12) |
| `CC GENERAL.csv` | Data mentah |
| `customer-segmentation-clustering_final.ipynb` | Analisis lengkap beserta output |
| `.streamlit/config.toml` | Tema terang aplikasi |

## Menjalankan aplikasi

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Menjalankan notebook

Letakkan `CC GENERAL.csv` di folder yang sama dengan notebook, lalu jalankan semua sel (Run All, sekitar 2 menit). Notebook menulis `dataset_bersih_cc.xlsx` dan folder `figures`.

## Hasil utama (k = 4)

| | K-Means | Ward |
|---|---|---|
| Silhouette | 0,272 | 0,227 |
| Davies-Bouldin | 1,413 | 1,621 |
| Calinski-Harabasz | 3.114 | 2.486 |

ARI antar metode 0,575, dan 80,3% nasabah mendapat jenis segmen yang sama. Empat segmen: Pengguna Tarik Tunai, Pembelanja Aktif, Pembelanja Cicilan, dan Nasabah Pasif.
