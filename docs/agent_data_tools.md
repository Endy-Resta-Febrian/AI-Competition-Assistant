# Tool data CSV untuk `/agent`

Agent (Gemma) sekarang punya tiga tool tambahan, semuanya **hanya membaca**,
membaca CSV bertahap, dan hanya untuk file di dalam folder yang diizinkan agent.

| Tool | Gunanya |
|---|---|
| `csv_missing_report` | Kolom yang punya data kosong: jumlah dan persen |
| `csv_column_summary` | Satu kolom: tipe, kosong, unik, nilai terbanyak (kategori atau label kelas) atau statistik angka |
| `csv_group_mean` | Rata-rata satu kolom angka per nilai kolom lain (mis. jarak per kelas) |

Tool lama tetap ada: `inspect_csv` (jumlah baris dan nama kolom),
`inspect_directory`, `get_project_status`, dan tool multimodal.

## Contoh

```
/agent Di data\raw\shipments_sample.csv, kolom mana yang punya data kosong?
/agent Berapa distribusi kelas di kolom status_penanganan pada data\raw\shipments_sample.csv?
/agent Rata-rata distance_km per status_penanganan di data\raw\shipments_sample.csv
data\raw\shipments_sample.csv kolom mana yang paling banyak kosong?
```
Baris terakhir dialihkan otomatis ke `/agent` oleh `/auto`. Perhatikan
`=== AGENT TOOL TRACE ===` di bawah jawaban untuk melihat tool yang dipakai.

## Batas

* Tiap tool membaca **200.000 baris pertama** secara bertahap (maks 1.000.000).
  Hasil selalu memuat `rows_read` dan `file_truncated_at_max_rows`; kalau
  file terpotong, angkanya hanya untuk bagian awal file, bukan seluruh data.
* File harus `.csv` dan berada di dalam folder yang diizinkan agent.
* Tool tidak menulis file dan tidak menjalankan perintah apa pun.
* Model agent kecil tetap bisa salah membaca hasil tool. Cocokkan angka penting
  dengan `/eda` atau pandas.
