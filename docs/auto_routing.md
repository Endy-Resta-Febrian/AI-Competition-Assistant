# Deteksi file otomatis di chat: `/auto`

Pesan chat biasa (bukan perintah) yang **diawali** path file diarahkan ke alat
yang cocok, dan alat itu mengganti model sendiri. Asisten ini berbasis
terminal, jadi "attach" berarti menulis path di awal pesan.

| Awal pesan | Diarahkan ke | Model |
|---|---|---|
| `gambar.png apa ini?` (png, jpg, jpeg, webp, bmp, gif, tif) | `/vision` | Qwen3-VL |
| `catatan.md rangkum` (md, txt, log) | `/reason --file catatan.md rangkum` | reasoning |
| `data.csv` | `/inspect data.csv` (hanya membaca, tanpa model) | tidak ada |
| `data.csv kolom apa saja?` | `/agent` (tool CSV: lihat `docs/agent_data_tools.md`) | Gemma |
| `suara.wav` / `klip.mp4` (wav, flac, mp3, ogg, m4a / mp4, mov, avi, mkv, webm) | metadata saja (format, durasi, sample rate, resolusi, fps, ...) | tidak ada |

Audio dan video belum "dipahami" model: yang dibaca hanya metadata (hanya
membaca, tanpa unduhan). Pertanyaan setelah path diabaikan dengan pemberitahuan.

Contoh:

```
D:\foto\a.jpg Ada berapa orang?
"D:\folder spasi\laporan.md" Tulis 5 poin ringkasan
reports\notes\eda_shipments_v3.md
data\raw\shipments_sample.csv
data\raw\shipments_sample.csv Kolom mana yang paling banyak kosong?
```

Setiap pengalihan mencetak satu baris `[auto] ...` agar kelihatan ke mana
pesanmu dikirim.

## Aturan

* Hanya token **pertama** yang dihitung. "lihat data.csv ya" tetap chat biasa.
* Perintah yang diawali `/` tidak pernah dialihkan.
* Format lain (pdf, docx, json) tidak dialihkan; jadi chat biasa.
* File teks mengikuti batas `/reason --file` (dipotong 6000 karakter, maks 2 MB).
  Tanpa pertanyaan, model diminta merangkum isi file.
* Path yang salah memunculkan pesan "tidak ditemukan" dari alat yang dituju,
  bukan dikirim ke model chat.
* CSV besar: `/inspect` membaca file baris demi baris (file 450 MB bisa
  beberapa menit). Untuk data sebesar itu buat sampel dulu.
* `/agent` memakai tool CSV baca-saja (nilai kosong, ringkasan kolom, rata-rata
  per grup), dibatasi 200.000 baris pertama per pertanyaan dan hanya untuk folder
  yang diizinkan agent (allowed roots); CSV di luar batas itu ditolak.

## Mematikan

```
/auto            status
/auto off        matikan semua deteksi (gambar, teks, CSV, audio, video) untuk sesi ini
/auto on         nyalakan lagi
/vision auto off matikan khusus gambar
```

Setelan hanya berlaku selama sesi berjalan; saat asisten dimulai ulang semuanya
aktif lagi.

Jangan dipakai saat training GPU (Task 1) berjalan, karena memuat model memakai VRAM.
