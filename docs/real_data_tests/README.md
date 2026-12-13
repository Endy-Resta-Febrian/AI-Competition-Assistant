# Tes asisten dengan dataset kompetisi asli

Tujuan: membuktikan Stage 1-18 jalan di data nyata, mencatat yang gagal, lalu memperbaikinya.
Data mentah, model, cache fitur, dan submission TIDAK disimpan di repo (lihat `.gitignore`).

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
| 3 | Fitur multi-tabel + model + submission | `scripts\arkavidia11\task1_baseline.py` |
| 4 | Validasi submission | `python -m src.prediction_submission validate-file` |

## Hasil per kompetisi
| Kompetisi | Tugas | Metrik | Hasil terbaik | Dokumen |
|---|---|---|---|---|
| Wine Quality (data\raw) | regresi, `quality` | - | sweep WARN (task ambigu, duplikat); UI selftest PASS | di bawah |
| ARKAVIDIA 11 Task 1 | klasifikasi 7 kelas, 9 tabel | Macro F1 | quick v2 (50k): 0,5073 holdout | [ARKAVIDIA11_TASK1.md](ARKAVIDIA11_TASK1.md) |

## Temuan umum
1. `sweep` membaca satu CSV per kali. Untuk kompetisi multi-tabel, penggabungan harus dibuat di skrip sendiri; tabel lookup/anak selalu WARN "no target" (wajar).
2. Wine Quality: `quality` angka 3-9, tool tidak bisa menebak klasifikasi atau regresi; tetapkan `task` di spec. Duplikat (240/937 baris) memang ada di dataset aslinya.
3. PowerShell 5.1: `Tee-Object -Append` menulis UTF-16 dan mencampur log. Semua skrip tes sekarang menulis log UTF-8 (`Add-Content -Encoding UTF8`).
4. CPU 100% saat training penuh: LightGBM memakai semua thread. Skrip sekarang punya `$Threads` (saran 6 dari 16), prioritas BelowNormal, dan agregasi per blok.

## Batas
Hasil validasi adalah holdout internal, bukan skor publik. Pengali kelas disetel di holdout yang sama, jadi skor "dengan bobot kelas" sedikit optimistis. Sampel quick (50 ribu pengiriman) tidak mewakili performa data penuh.