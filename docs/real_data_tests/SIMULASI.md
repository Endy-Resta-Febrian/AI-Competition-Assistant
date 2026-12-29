# Catatan simulasi pada dataset kompetisi

Percobaan yang sudah dijalankan dengan asisten atau notebook repo ini. Hanya angka yang benar-benar tercatat yang ditulis di sini, dan percobaan yang gagal ikut dicatat. Data mentah dan file submission tidak disimpan di repo.

**Validasi** adalah skor internal di data train. **Leaderboard** adalah skor dari Kaggle. "Belum tercatat" berarti skornya belum ada, bukan nol.

## Ringkasan

| Dataset | Tugas | Metrik | Validasi terbaik | Leaderboard |
|---|---|---|---:|---:|
| Titanic | dua kelas, tabel | Accuracy (lebih besar lebih baik) | 0,8417 (5 fold) | 0,77 |
| House Prices | regresi, tabel | RMSLE (lebih kecil lebih baik) | 0,1284 (5 fold) | **0,12636** |
| Spaceship Titanic | dua kelas, tabel | Accuracy | belum tercatat | **0,80547** |
| ARKAVIDIA 11 Task 1 | 7 kelas, 9 tabel | Macro F1 | 0,6113 (satu holdout) | 0,5869 public / 0,5854 private |
| ARKAVIDIA 11 Task 3 | tebak kata terenkripsi | Accuracy@2 | 13,0% (model mini, 60 mesin) | belum tercatat |
| DAC 2026 | pilih klaim untuk diaudit | NormalizedRecall | 0,970 (5 fold) | belum tercatat |
| DATASCAPE | 3 kelas, gambar | Macro F1 | 0,879 (rata-rata 5 fold, mungkin terlalu tinggi) | belum tercatat |
| DATASLAYER | dua kelas, video | F1 | 0,733 (5 fold per orang) | belum tercatat |

## Tabel dengan `/code`

Skrip ditulis oleh OmniCoder di laptop (28 Desember 2026), lalu dijalankan lewat [`/code`](../code_command.md).

### Titanic

891 baris, accuracy rata-rata 5 fold.

| Percobaan | Model terbaik | Validasi | Leaderboard |
|---|---|---:|---:|
| 1. Kolom asli | LightGBM | 0,8305 | tidak diunggah |
| 2. Tambah gelar dari `Name` dan ukuran keluarga | regresi logistik | 0,8417 | 0,77 |

Validasi sekitar 0,07 lebih tinggi daripada leaderboard. Datanya kecil, jadi kenaikan 0,01 di validasi belum tentu berarti.

### House Prices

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

### Spaceship Titanic

| Percobaan | Leaderboard |
|---|---:|
| 1. Percobaan pertama | 0,79494 |
| 2. Percobaan kedua | **0,80547** |

Skor validasinya tidak tercatat. Untuk percobaan kedua disarankan memecah `Cabin`, menghitung ukuran grup, dan menjumlahkan pengeluaran, tetapi skripnya tidak diperiksa.

## ARKAVIDIA 11

**Task 1:** 1.243.617 baris train dan 362.245 baris test. Angka lengkapnya ada di [hasil Task 1](../task_intelligence/ARKAVIDIA11_TASK1_HASIL.md) dan [baseline tangan](ARKAVIDIA11_TASK1.md).

| Percobaan | Validasi (Macro F1) | Leaderboard |
|---|---:|---:|
| Baseline tangan, sampel 50 ribu | 0,5073 | tidak diunggah |
| `core-1` | 0,5788 | belum tercatat |
| `core-1` dengan kolom turunan dan CatBoost | 0,5945 | 0,576 (public atau private tidak tercatat) |
| `core-3` | **0,6113** | **0,5869 public / 0,5854 private** |

**Task 2:** baru ada notebook. Belum ada skor.

**Task 3:** model mini dilatih 1 epoch di CPU, hanya untuk memastikan alurnya jalan.

| Data uji | Accuracy@2 model | Tebakan sederhana |
|---|---:|---:|
| 60 mesin baru, 6 contoh | 13,0% | 4,3% |
| Mesin yang ada di train, 12 contoh | 13,2% | 4,6% |

Skor model penuh di GPU belum tercatat.

**Task 4:** baru diuji dengan gambar buatan. Belum ada skor.

## DAC 2026

NormalizedRecall dari 5 fold, kecuali disebut lain. Memilih acak memberi sekitar 0,50.

| Percobaan | Validasi |
|---|---:|
| Setelan bawaan repo, satu holdout | 0,900 |
| Notebook tanpa kode wilayah | 0,912 |
| LightGBM dengan kolom kategori asli | 0,964 |
| Notebook akhir | **0,970** |

## DATASCAPE

Kelasnya Aman, Rusak, dan Lainnya. Selalu menebak kelas terbesar memberi accuracy 0,722 dan Macro F1 0,279.

| Percobaan | Accuracy | Macro F1 |
|---|---:|---:|
| MobileNetV3-Small dari nol, versi lama | 0,643 | 0,377 |
| MobileNetV3-Small dari nol, 24 Desember 2026 | 0,745 | 0,646 |
| Perintah yang sama, diulang | tidak dicatat | 0,637 |
| Notebook DINOv2, rata-rata 5 fold | tidak dicatat | **0,879** |
| SVM di atas fitur DINOv2 | tidak dicatat | 0,821 (0,855 setelah disetel) |

- Tiga baris pertama memakai satu holdout, jadi tidak bisa dibandingkan langsung dengan angka 5 fold.
- Pada percobaan 24 Desember, sekitar 41% gambar Rusak tidak terdeteksi.
- Angka DINOv2 mungkin terlalu tinggi: sekitar 447 dari 2.997 gambar (15%) adalah salinan gambar lain, sehingga gambar yang sama bisa masuk ke train dan validasi.

## DATASLAYER

416 video dari 26 orang. Orang yang sama tidak pernah ada di train dan validasi sekaligus.

| Percobaan | Skor | Pembanding |
|---|---:|---:|
| Alur video umum, random forest, 20 orang train dan 6 orang uji | Macro F1 0,687 | 0,333 (kelas terbesar) |
| `src.dataslayer`, gerakan saja, terbaik | F1 0,659 | 0,667 (selalu "cheat") |
| `src.dataslayer`, pose saja, terbaik | F1 0,682 | 0,667 |
| `src.dataslayer`, gerakan dan pose, regresi logistik | F1 0,711 | 0,667 |
| `src.dataslayer`, gerakan dan pose, boosting | **F1 0,733** | 0,667 |

Aksi yang paling sulit dikenali adalah `looking_around` (0,577), `checking_smartwatch` (0,596), dan `repeated_peeking` (0,635). Data test berupa folder gambar, jadi submission butuh model yang dilatih ulang dengan `--for-sequences` ([panduan](../dataslayer/README.md)). Skor model itu belum tercatat.

## Yang dipelajari

1. Skor yang terlalu bagus biasanya kebocoran. RMSE 0,0136 di House Prices datang dari target yang ikut menjadi fitur.
2. Validasi bisa meleset ke dua arah: Titanic 0,07 dan ARKAVIDIA Task 1 0,02 terlalu optimistis, sedangkan House Prices sedikit lebih baik di leaderboard.
3. Memperbaiki rumus fitur lebih membantu daripada menambah fitur (House Prices percobaan 5 dan 6).
4. Bandingkan selalu dengan tebakan paling sederhana. Gerakan saja di DATASLAYER kalah dari selalu menjawab "cheat".
5. Baca skrip buatan model kecil sebelum memercayai hasilnya (House Prices percobaan 4).

## Menambah catatan

Tulis dataset, metrik, cara validasi, skor validasi, dan skor leaderboard. Tabel [run log](../run_log/README.md) menyimpan skor validasi secara otomatis. Jangan masukkan baris data, gambar, atau file submission.
