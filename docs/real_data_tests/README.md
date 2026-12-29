# Tes asisten dengan dataset kompetisi asli

Tujuan: membuktikan Stage 1-18 jalan di data nyata, mencatat yang gagal, lalu memperbaikinya.
Data mentah, model, cache fitur, dan submission TIDAK disimpan di repo (lihat `.gitignore`).

Percobaan yang tercatat pada delapan dataset, termasuk yang gagal, ada di [catatan simulasi](SIMULASI.md).

## Susunan data lokal (tidak di-commit)
```
data\real\<kompetisi>\...
data\real\arkavidia11\task1\ train\ test\ customers.csv ... sample_submission.csv
```

## Level tes
| Level | Isi | Alat |
|---|---|---|
| 1 | Kompatibilitas CSV, target/task, pasangan train/test; UI self-test | `python -m src.cross_testing sweep --data DIR [--spec FILE]`, `python -m src.ui selftest --data DIR` |
| 2 | Struktur multi-tabel (baris, kolom, kunci join) | skrip Level 1 per task |
| 3 | Fitur multi-tabel + model + submission | `python -m src.task_intelligence`, atau baseline tangan `scripts\arkavidia11\task1_baseline.py` |
| 4 | Validasi submission | `python -m src.prediction_submission validate-file` |

## Hasil per kompetisi
| Kompetisi | Tugas | Metrik | Hasil terbaik | Dokumen |
|---|---|---|---|---|
| Wine Quality (data\raw) | regresi, `quality` | - | sweep WARN (task ambigu, duplikat); UI selftest PASS | di bawah |
| ARKAVIDIA 11 Task 1 | klasifikasi 7 kelas, 9 tabel | Macro F1 | `core-3` LightGBM: 0,6113 holdout; leaderboard 0,5869 public / 0,5854 private | [Hasil Task 1](../task_intelligence/ARKAVIDIA11_TASK1_HASIL.md), [baseline tangan](ARKAVIDIA11_TASK1.md) |
| Titanic, House Prices, Spaceship Titanic | tabel, lewat `/code` | Accuracy, RMSLE | leaderboard 0,77; 0,12636; 0,80547 | [Catatan simulasi](SIMULASI.md#tabel-dengan-code) |
| DAC 2026, DATASCAPE, DATASLAYER | tabel, gambar, video | berbeda-beda | baru skor validasi | [Catatan simulasi](SIMULASI.md) |

## Temuan umum
1. `sweep` membaca satu CSV per kali. Untuk kompetisi multi-tabel, penggabungan dilakukan oleh [Task Intelligence](../task_intelligence/README.md) (`/task`, Phase 19); tabel lookup/anak selalu WARN "no target" (wajar).
2. Wine Quality: `quality` angka 3-9, tool tidak bisa menebak klasifikasi atau regresi; tetapkan `task` di spec. Duplikat (240/937 baris) memang ada di dataset aslinya.
3. PowerShell 5.1: `Tee-Object -Append` menulis UTF-16 dan mencampur log. Semua skrip tes sekarang menulis log UTF-8 (`Add-Content -Encoding UTF8`).
4. CPU 100% saat training penuh: LightGBM memakai semua thread. Skrip sekarang punya `$Threads` (saran 6 dari 16), prioritas BelowNormal, dan agregasi per blok.

## Batas
Skor holdout adalah validasi internal, bukan skor publik. Pada Task 1 holdout sekitar 0,02 lebih tinggi daripada leaderboard. Pengali kelas disetel di holdout yang sama, jadi skor "dengan bobot kelas" sedikit optimistis. Sampel quick (50 ribu pengiriman) tidak mewakili performa data penuh.