# Task Intelligence - ringkasan hasil pada ARKAVIDIA 11 Task 1

Dokumen ini hanya mencatat hasil yang sudah dijalankan di mesin pengguna. Data mentah, model, dan cache tidak ada di repo.

## Pemahaman data (tanpa model bahasa)
* Tabel utama `shipments` (id `shipment_id`, target `status_penanganan`, 7 kelas), 5 tabel lookup (customers, couriers, hubs, service_packages, promotions), 3 tabel anak (scan_events, route_segments, invoices).
* 12 relasi terdeteksi oleh kode (kecocokan nilai kunci), termasuk `couriers.hub_id -> hubs` (dua lompatan) dan `route_segments.segmen_hub_id -> hubs`.
* Nilai `TANPA_PROMO` di `promo_id` dikenali sebagai penanda, bukan kunci yang rusak.

## Pemahaman tugas (Qwen 7B lokal, JSON kecil, divalidasi terhadap data)
* task_type, target + id, metrik (Macro F1, makin besar makin baik), jenis prediksi: semua `agree` antara model dan data.
* Aturan: LLM dan AutoML dilarang membuat prediksi (PROHIBITED, dibuktikan dengan kutipan dari teks). Pelabelan manual dan model pretrained: status terakhir yang dilaporkan UNKNOWN sebelum perbaikan 19.5; periksa ulang `competition_spec.json` setelah 19.5 dan koreksi `context.md` bila hasil OCR salah.
* PDF konteks berupa gambar: dibaca dengan OCR opsional (rapidocr), teks hasil OCR disimpan di `context.md` untuk dikoreksi pengguna lalu dipakai lewat `--context`.

## Pelatihan penuh (train, tanpa Qwen)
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

## Bundel notebook inferensi
`python -m src.task_intelligence notebook --run <run> --out <folder>` menghasilkan: `model.txt`, `encoders.joblib`, `model_meta.json`, `inference.ipynb`, `requirements.txt`, `README.txt`.
Notebook memakai `RETRAIN = False`: memuat model dan membuat `submission.csv` dari data uji tanpa melatih ulang. Pustaka inti (`pipeline_core`) tertanam di dalam notebook, jadi tidak butuh paket `src`. Tidak ada pemanggilan model bahasa di jalur prediksi (diuji).

## Verifikasi
Regresi penuh di mesin pengguna: 2633 (Phase 19), 2639, 2650 tes lulus. Prediksi dari model tersimpan sama persis dengan submission saat pelatihan.

## Berikutnya
Peningkatan skor: fitur urutan event scan/rute/invoice, kunci pasangan untuk target encoding, laporan per kelas + confusion matrix (`report`), tuning dan refit. Hasil akan dicatat setelah dijalankan di data penuh.