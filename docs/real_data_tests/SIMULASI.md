# Catatan simulasi pada dataset kompetisi

Percobaan pada dataset yang sudah punya skor Kaggle, dijalankan dengan asisten atau skrip repo ini. Hanya angka yang benar-benar tercatat yang ditulis di sini, dan percobaan yang gagal ikut dicatat. Data mentah dan file submission tidak disimpan di repo.

**Validasi** adalah skor internal di data train. **Leaderboard** adalah skor dari Kaggle. "Belum tercatat" berarti skornya belum ada, bukan nol.

## Ringkasan

| Tujuan | Tugas | Metrik | Validasi terbaik | Leaderboard |
|---|---|---|---:|---:|
| Keselamatan penumpang kapal | dua kelas, tabel | Accuracy (lebih besar lebih baik) | 0,8417 (5 fold) | 0,77 |
| Harga rumah | regresi, tabel | RMSLE (lebih kecil lebih baik) | 0,1284 (5 fold) | **0,12636** |
| Perpindahan penumpang antariksa | dua kelas, tabel | Accuracy | belum tercatat | **0,80547** |
| Status pengiriman | 7 kelas, 9 tabel | Macro F1 | 0,6113 (satu holdout) | 0,5869 public / 0,5854 private |

## Tabel dengan `/code`

Skrip ditulis oleh OmniCoder di laptop (28 Desember 2026), lalu dijalankan lewat [`/code`](../code_command.md).

### Keselamatan penumpang kapal

891 baris, accuracy rata-rata 5 fold.

| Percobaan | Model terbaik | Validasi | Leaderboard |
|---|---|---:|---:|
| 1. Kolom asli | LightGBM | 0,8305 | tidak diunggah |
| 2. Tambah gelar dari `Name` dan ukuran keluarga | regresi logistik | 0,8417 | 0,77 |

Validasi sekitar 0,07 lebih tinggi daripada leaderboard. Datanya kecil, jadi kenaikan 0,01 di validasi belum tentu berarti.

### Harga rumah

1.460 baris. Dua percobaan pertama memakai RMSE dalam satuan harga, sisanya RMSLE seperti di Kaggle.

| Percobaan | Fitur | Validasi | Leaderboard |
|---|---:|---:|---:|
| 1. Target log harga | 80 | RMSE 0,0136, **tidak sah** | gagal dibuat |
| 2. `SalePrice` langsung sebagai target | 79 | RMSE 28.335 | 0,13179 |
| 3. Metrik RMSLE, tambah luas total, umur rumah, kamar mandi | 82 | 0,1301 | tidak diunggah |
| 4. Diminta seleksi variabel | 82 | 0,1301 | tidak diunggah |
| 5. Rumus umur rumah dan kamar mandi diperbaiki | 82 | **0,1284** | **0,12636** |
| 6. Tambah urutan nilai kualitas, umur renovasi, luas teras | 86 | 0,1304 | tidak diunggah |

- Percobaan 1 bocor: `SalePrice` asli ikut menjadi fitur. Pencegahannya ditambahkan di PR 35.
- Percobaan 4 tidak menguji seleksi variabel, karena skripnya hanya berisi komentar tentang itu. Stepwise yang sebenarnya ditambahkan di PR 38 dan belum dicoba pada data ini.
- Percobaan 6 lebih buruk, jadi hasil yang dipakai adalah percobaan 5 (75% LightGBM dan 25% Extra Trees).

### Perpindahan penumpang antariksa

| Percobaan | Leaderboard |
|---|---:|
| 1. Percobaan pertama | 0,79494 |
| 2. Percobaan kedua | **0,80547** |

Skor validasinya tidak tercatat. Untuk percobaan kedua disarankan memecah `Cabin`, menghitung ukuran grup, dan menjumlahkan pengeluaran, tetapi skripnya tidak diperiksa.

## Status pengiriman

1.243.617 baris train dan 362.245 baris test. Angka lengkapnya ada di [hasil status pengiriman](../task_intelligence/STATUS_PENGIRIMAN_HASIL.md) dan [baseline tangan](STATUS_PENGIRIMAN.md).

| Percobaan | Validasi (Macro F1) | Leaderboard |
|---|---:|---:|
| Baseline tangan, sampel 50 ribu | 0,5073 | tidak diunggah |
| `core-1` | 0,5788 | belum tercatat |
| `core-1` dengan kolom turunan dan CatBoost | 0,5945 | 0,576 (public atau private tidak tercatat) |
| `core-3` | **0,6113** | **0,5869 public / 0,5854 private** |

## Yang dipelajari

1. Skor yang terlalu bagus biasanya kebocoran. RMSE 0,0136 di data harga rumah datang dari target yang ikut menjadi fitur.
2. Validasi bisa meleset ke dua arah: keselamatan penumpang 0,07 dan status pengiriman 0,02 terlalu optimistis, sedangkan harga rumah sedikit lebih baik di leaderboard.
3. Memperbaiki rumus fitur lebih membantu daripada menambah fitur (harga rumah, percobaan 5 dan 6).
4. Baca skrip buatan model kecil sebelum memercayai hasilnya (harga rumah, percobaan 4).

## Menambah catatan

Tambahkan dataset setelah skor Kaggle-nya ada. Tulis tujuan kompetisinya, bukan namanya, lalu metrik, cara validasi, skor validasi, dan skor leaderboard. Tabel [run log](../run_log/README.md) menyimpan skor validasi secara otomatis. Jangan masukkan baris data, gambar, atau file submission.
