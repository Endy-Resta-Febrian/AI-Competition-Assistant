# Task Intelligence - ringkasan hasil pada ARKAVIDIA 11 Task 1

Dokumen ini hanya mencatat hasil yang sudah dijalankan di mesin pengguna. Data mentah, model, dan cache tidak ada di repo.

## Ringkasan skor (Macro F1)
| Model | Tanggal | Holdout internal | Leaderboard |
|---|---|---:|---:|
| `core-1`, LightGBM | 2026-12-15 | 0,5788 | belum dicatat |
| `core-1` + kolom turunan, LightGBM + CatBoost | 2026-12-16/17 | 0,5945 | 0,576 (public/private tidak dicatat) |
| `core-3`, LightGBM | 2026-12-17 | 0,6113 | **0,58693 public / 0,58536 private** |

Holdout sekitar 0,02 lebih tinggi daripada leaderboard, jadi angka holdout optimistis.

## Pemahaman data (tanpa model bahasa)
* Tabel utama `shipments` (id `shipment_id`, target `status_penanganan`, 7 kelas), 5 tabel lookup (customers, couriers, hubs, service_packages, promotions), 3 tabel anak (scan_events, route_segments, invoices).
* 12 relasi terdeteksi oleh kode (kecocokan nilai kunci), termasuk `couriers.hub_id -> hubs` (dua lompatan) dan `route_segments.segmen_hub_id -> hubs`.
* Nilai `TANPA_PROMO` di `promo_id` dikenali sebagai penanda, bukan kunci yang rusak.

## Pemahaman tugas (Qwen 7B lokal, JSON kecil, divalidasi terhadap data)
* task_type, target + id, metrik (Macro F1, makin besar makin baik), jenis prediksi: semua `agree` antara model dan data.
* Aturan: LLM dan AutoML dilarang membuat prediksi (PROHIBITED, dibuktikan dengan kutipan dari teks). Pelabelan manual dan model pretrained: status terakhir yang dilaporkan UNKNOWN sebelum perbaikan 19.5; periksa ulang `competition_spec.json` setelah 19.5 dan koreksi `context.md` bila hasil OCR salah.
* PDF konteks berupa gambar: dibaca dengan OCR opsional (rapidocr), teks hasil OCR disimpan di `context.md` untuk dikoreksi pengguna lalu dipakai lewat `--context`.

## Pelatihan penuh pertama, `core-1` (tanpa Qwen)
| Hal | Nilai |
|---|---|
| Macro F1 validasi (bobot kelas disetel) | 0,5788 |
| Macro F1 validasi (argmax) | 0,5768 |
| Akurasi | 0,678 |
| Log loss | 0,914 |
| Fitur / iterasi / waktu latih / thread | 317 / 323 / 817 s / 6 |
| Run | run_20261215_004555 |

Sebaran kelas train: normal 473k, konfirmasi_alamat 273k, tertunda_operasional 185k, gagal_antar_awal 124k, retur_pengirim 88k, rusak_perjalanan 62k, klaim_hilang 38k.
Skor adalah holdout internal 20 persen, bukan skor publik; pengali kelas disetel di holdout yang sama sehingga sedikit optimistis.
Pembanding sampel 50 ribu (holdout 10 ribu, sama pipeline): 0,4989 argmax / 0,5119 dengan bobot kelas.

## Pelatihan penuh `core-3` (Phase 19.9)
| Hal | Nilai |
|---|---|
| Macro F1 validasi (bobot kelas disetel / argmax) | 0,6113 / 0,6093 |
| Akurasi | 0,699 |
| Log loss | 0,846 |
| Fitur / iterasi / waktu latih | 549 / 443 / 2711 s |
| Run | run_20261217_134621 |

## Validasi silang dan blend `cv` (Phase 19.10)
Baru diuji pada sampel 40 ribu baris, satu dari lima fold: blend LightGBM 0,7 dan CatBoost 0,3 mendapat Macro F1 0,5203
(disetel) atau 0,5127 (disetel di separuh baris, dinilai di separuh lain), dibanding 0,5040 untuk LightGBM saja.
Hasil `cv` pada data penuh belum dicatat.

## Bundel notebook inferensi
`python -m src.task_intelligence notebook --run <run> --out <folder>` menghasilkan: `model.txt`, `encoders.joblib`, `model_meta.json`, `inference.ipynb`, `requirements.txt`, `README.txt`.
Notebook memakai `RETRAIN = False`: memuat model dan membuat `submission.csv` dari data uji tanpa melatih ulang. Kode fitur (`pipeline_core`, ditambah `cross_features` untuk `core-3`) tertanam di dalam notebook, jadi tidak butuh paket `src`. Tidak ada pemanggilan model bahasa di jalur prediksi (diuji).

## Verifikasi
* Regresi penuh di mesin pengguna lulus setelah tiap pemasangan: 2.633 tes (Phase 19), 2.639 (19.4), 2.650 (19.5), 2.708 (19.9), 2.712 (19.10).
* Prediksi dari model tersimpan sama persis dengan submission saat pelatihan.
* Notebook `core-3` dijalankan pada data penuh (2026-12-23). Submission-nya punya SHA-256 yang sama dengan run asli.

## Berikutnya
1. Jalankan `cv` 5 fold pada data penuh, lalu bandingkan `oof_macro_f1_tuned_half_split` dengan leaderboard.
2. Tambahkan CatBoost di atas `core-3` bila hasil langkah 1 mendukung.
3. Mulai Task 2 sampai 4 setelah konteks soalnya diterima.
