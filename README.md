# Prediksi Harga Close S&P 500 Menggunakan LSTM

Tugas Deep Learning: *RNN and LSTM Practice*

**Nama:** _(isi)_  
**NIM:** _(isi)_

- Google Colab: https://colab.research.google.com/drive/1rE3PgR-gmlpSkWtrZUQUk6cA-d4h1DIr?usp=sharing
- Notebook di repositori ini: [LSTM_Prediksi_SP500.ipynb](LSTM_Prediksi_SP500.ipynb)

## Daftar Isi

1. [Introduction](#1-introduction)
2. [Case Description](#2-case-description)
3. [Data Description](#3-data-description)
4. [Performance Analysis](#4-performance-analysis)
5. [Coding](#5-coding)

---

## 1. Introduction

S&P 500 adalah indeks saham yang berisi sekitar 500 perusahaan besar di Amerika Serikat dan sering dipakai sebagai gambaran kondisi pasar saham AS. Pergerakan hariannya membentuk **data deret waktu**, yaitu data yang urutannya mengandung informasi.

**Recurrent Neural Network (RNN)** dirancang untuk data berurutan karena meneruskan *hidden state* antar waktu. RNN sederhana rentan terhadap *vanishing gradient* sehingga sulit mempelajari ketergantungan jangka panjang. **Long Short-Term Memory (LSTM)** mengurangi masalah ini dengan *cell state* dan tiga gerbang (*forget*, *input*, dan *output gate*).

Proyek ini menerapkan LSTM pada data nyata S&P 500 dan menguji secara jujur apakah model tersebut lebih baik daripada tebakan sederhana.

## 2. Case Description

**Permasalahan:** memprediksi harga penutupan (*close*) S&P 500 pada **hari perdagangan berikutnya** berdasarkan data **60 hari perdagangan sebelumnya**.

| Komponen | Keterangan |
|---|---|
| Jenis tugas | Regresi deret waktu, *many-to-one* |
| Input | 60 hari × 6 fitur |
| Output model | *Log return* hari berikutnya |
| Output akhir | Harga close hari berikutnya |
| Pembanding | *Naive baseline*: harga besok = harga hari ini |

Model tidak memprediksi harga secara langsung. Harga indeks memiliki tren naik sehingga harga pada periode uji dapat berada di luar rentang data latih, kondisi yang sulit ditangani LSTM. Karena itu model memprediksi *log return*, lalu hasilnya dikonversi menjadi harga:

$$r_{t+1} = \ln\left(\frac{Close_{t+1}}{Close_t}\right), \qquad \widehat{Close}_{t+1} = Close_t \cdot e^{\hat r_{t+1}}$$

## 3. Data Description

### 3.1 Sumber data

| Item | Keterangan |
|---|---|
| Sumber | [Yahoo Finance](https://finance.yahoo.com/quote/%5EGSPC/history/), diambil dengan library `yfinance` |
| Ticker | `^GSPC` |
| Frekuensi | Harian |
| Periode | 2 Januari 2020 – 31 Desember 2025 |
| Jumlah baris | 1.508 (1.507 setelah pembersihan) |
| Kolom | Open, High, Low, Close, Volume |

### 3.2 Statistik deskriptif (sebelum pembersihan)

| Statistik | Open | High | Low | Close | Volume (miliar) |
|---|---:|---:|---:|---:|---:|
| Rata-rata | 4.583,26 | 4.609,69 | 4.554,93 | 4.584,09 | 4,50 |
| Standar deviasi | 1.028,00 | 1.027,96 | 1.027,50 | 1.027,99 | 1,07 |
| Minimum | 2.290,71 | 2.300,73 | 2.191,86 | 2.237,40 | 0,00 |
| Median | 4.381,00 | 4.410,66 | 4.358,02 | 4.381,07 | 4,28 |
| Maksimum | 6.936,02 | 6.945,77 | 6.921,60 | 6.932,05 | 9,98 |

### 3.3 Pembersihan data

- Tidak ada *missing value* dan tidak ada tanggal duplikat.
- Satu baris dengan nilai tidak positif (volume 0) dihapus. Akibatnya, satu nilai *return* sesudahnya mencakup rentang dua hari perdagangan.

### 3.4 Fitur

| Fitur | Perhitungan | Makna |
|---|---|---|
| `log_return` | ln(Close_t / Close_t−1) | Perubahan harga harian |
| `hl_range` | (High − Low) / Close | Rentang pergerakan harian |
| `oc_change` | (Close − Open) / Open | Perubahan dari buka ke tutup |
| `volume_change` | ln(Volume_t / Volume_t−1) | Perubahan volume |
| `ma10_ratio` | Close / MA10 − 1 | Posisi harga terhadap rata-rata 10 hari |
| `volatility10` | Standar deviasi `log_return` 10 hari | Volatilitas jangka pendek |

Semua fitur pada hari *t* hanya memakai informasi sampai penutupan hari *t*.

### 3.5 Pembagian data

Data dibagi secara kronologis (tanpa diacak) dengan rasio 70/15/15. Tanggal di bawah adalah tanggal input; targetnya adalah hari perdagangan berikutnya.

| Bagian | Baris | Periode | Jumlah sequence |
|---|---:|---|---:|
| Train | 1.047 | 16 Jan 2020 – 15 Mar 2024 | 988 |
| Validation | 224 | 18 Mar 2024 – 6 Feb 2025 | 224 |
| Test | 225 | 7 Feb 2025 – 30 Des 2025 | 225 |

`StandardScaler` hanya di-*fit* pada data train untuk mencegah kebocoran data (*data leakage*).

## 4. Performance Analysis

### 4.1 Proses training

| Epoch | Train loss | Validation loss |
|---:|---:|---:|
| 1 | 0,6272 | 0,3266 |
| **3 (terbaik)** | **0,6190** | **0,3246** |
| 18 (berhenti) | 0,5931 | 0,3317 |

*Early stopping* menghentikan training pada epoch 18 dan mengembalikan bobot epoch 3. Train loss terus turun, tetapi validation loss tidak membaik. Ini menunjukkan bahwa pola yang dapat digeneralisasi dari fitur tersebut sangat lemah. Validation loss yang lebih rendah daripada train loss kemungkinan karena periode validasi lebih tenang daripada periode latih, yang memuat gejolak 2020 dan 2022.

### 4.2 Hasil pada data test

| Metrik | LSTM | Naive Baseline |
|---|---:|---:|
| MAE (poin) | **43,84** | 44,33 |
| RMSE (poin) | **67,93** | 68,38 |
| MAPE (%) | **0,730** | 0,738 |
| R² | **0,9799** | 0,9796 |

| Akurasi arah (naik/turun) | Nilai |
|---|---:|
| LSTM | 57,78% (130 dari 225) |
| Selalu menebak "naik" | 57,33% (129 dari 225) |

### 4.3 Interpretasi

- **LSTM hanya sedikit sekali lebih baik daripada naive baseline.** MAE turun sekitar 1,1% dan RMSE sekitar 0,66%.
- **Akurasi arah hanya unggul satu hari** dari 225 hari dibanding selalu menebak "naik". Dengan satu periode uji, selisih sekecil ini tidak cukup untuk menyimpulkan bahwa model memiliki kemampuan prediksi.
- **R² yang tinggi (0,98) bukan bukti model yang bagus.** Naive baseline memperoleh nilai yang hampir sama, karena harga hari ini sudah sangat dekat dengan harga besok.
- **Grafik prediksi tampak tertinggal sekitar satu hari** dari data aktual, tanda bahwa prediksi sangat dekat dengan harga hari sebelumnya.
- **Error terbesar (sekitar 460 poin) terjadi pada April 2025.** Ini bertepatan dengan 9 April 2025, ketika S&P 500 [naik 9,5%](https://finance.yahoo.com/news/stock-futures-struggle-trumps-reciprocal-111039567.html) setelah pengumuman penundaan tarif. Peristiwa berita seperti ini tidak dapat diketahui dari data harga dan volume sebelumnya.

### 4.4 Prediksi setelah data terakhir

| Item | Nilai |
|---|---:|
| Close 31 Desember 2025 | 6.845,50 |
| Prediksi hari perdagangan berikutnya | 6.847,86 (+0,034%) |

### 4.5 Kesimpulan

LSTM berhasil diterapkan dari pengambilan data sampai prediksi, dengan MAPE 0,73% pada data test. Namun, kinerjanya praktis setara dengan naive baseline. Pada pengaturan ini, 60 hari data harga dan volume belum memberikan informasi tambahan yang berarti untuk memprediksi harga S&P 500 hari berikutnya.

### 4.6 Keterbatasan dan pengembangan

**Keterbatasan:** hanya satu periode test dan satu kali training; tidak memakai berita atau data makroekonomi; hasil dapat sedikit berbeda jika dijalankan ulang. Proyek ini untuk pembelajaran, **bukan saran investasi**.

**Pengembangan:** menambah data VIX, suku bunga, atau indikator teknikal; memakai *walk-forward validation*; melakukan *hyperparameter tuning*; membandingkan dengan RNN sederhana, GRU, dan model statistik.

## 5. Coding

### 5.1 Alur program

```
Yahoo Finance → Pembersihan → Feature engineering → Split kronologis → Normalisasi
→ Sliding window 60 hari → LSTM → Evaluasi → Prediksi
```

### 5.2 Cara menjalankan

**Google Colab:** buka link di atas, lalu pilih **Runtime → Run all**.

**Lokal:**

```bash
pip install -r requirements.txt
jupyter notebook LSTM_Prediksi_SP500.ipynb
```

Di Jupyter lokal, baris `!pip install` pada cell pertama boleh dilewati.

### 5.3 Potongan kode utama

Mengambil data:

```python
df = yf.download("^GSPC", start="2020-01-01", end="2026-01-01",
                 interval="1d", auto_adjust=False, progress=False)
```

Membentuk sequence:

```python
WINDOW = 60

def make_sequences(start, end):
    idx = np.arange(max(start, WINDOW - 1), end)
    X = np.array([X_all[i - WINDOW + 1:i + 1] for i in idx], dtype="float32")
    y = y_all[idx].astype("float32")
    return X, y, idx
```

Arsitektur model:

```python
model = models.Sequential([
    layers.Input(shape=(WINDOW, len(FEATURES))),
    layers.LSTM(64, return_sequences=True),
    layers.Dropout(0.2),
    layers.LSTM(32),
    layers.Dropout(0.2),
    layers.Dense(16, activation="relu"),
    layers.Dense(1)
])
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
              loss="mse", metrics=["mae"])
```

### 5.4 Konfigurasi training

| Parameter | Nilai |
|---|---|
| Cost function | Mean Squared Error pada return ternormalisasi |
| Optimizer | Adam, learning rate awal 0,001 |
| Batch size | 32 |
| Epoch maksimum | 100 |
| Early stopping | *patience* 15, bobot terbaik dikembalikan |
| ReduceLROnPlateau | faktor 0,5, *patience* 7 |
| Seed | 42 |
| Versi | TensorFlow 2.21.0, yfinance 1.8.0 |

## Referensi

- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.
- Data: [Yahoo Finance – S&P 500 (^GSPC)](https://finance.yahoo.com/quote/%5EGSPC/history/)
