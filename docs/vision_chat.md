# Tanya gambar: `/vision`

`/vision` mengirim gambar dan pertanyaan ke model vision lokal (profil
`vision` di `config/models.json`, misalnya `qwen_qwen3-vl-8b-instruct`).
Sebelum mengirim, asisten memuat model vision dan membongkar model besar
lain (VRAM 6 GB). Perintah berikutnya (`/agent`, `/ask`, chat biasa) memuat
modelnya sendiri lagi.

## Cara pakai

Di asisten (`python -m src.main`):

```
/vision gambar.png Apa isi gambar ini?
/vision "D:\data folder\foto.jpg" Ada berapa orang di foto?
/vision a.png b.png Apa bedanya?
/vision gambar.png                 (tanpa pertanyaan: model menjelaskan isi gambar)
/vision Apa itu OCR?               (teks saja, tanpa gambar)
/vision                            (bantuan)
```

* Path gambar ditulis **di awal**, sebelum pertanyaan. Maksimal 4 gambar.
* Path relatif dihitung dari folder tempat asisten dijalankan.
* Path dengan spasi: pakai tanda kutip. Tanpa kutip juga bisa kalau filenya ada.
* Format: png, jpg, jpeg, webp, bmp, gif (frame pertama), tif.
* Kalau file gambar tidak ada, tidak ada yang dikirim dan model tidak diganti.

## Otomatis dari chat biasa

Pesan chat biasa yang **diawali** path gambar langsung dikirim ke model vision,
tanpa mengetik `/vision`:

```
D:\data\foto.jpg Ada berapa orang di foto ini?
"D:\folder spasi\a.png" "D:\folder spasi\b.png" apa bedanya?
```

* Hanya token pertama yang diperiksa. Kalimat yang menyebut `foto.png` di
  tengah (misalnya "lihat foto.png ini") tetap ke model chat biasa.
* Perintah (`/...`) tidak pernah dianggap gambar.
* Jawaban vision ikut masuk ke riwayat chat. Pesan berikutnya tanpa gambar
  ("jadi mana yang paling bagus?") dijawab model chat (Qwen coder) yang sudah
  tahu jawaban vision tadi, dan model otomatis dipindah kembali.
* `/agent` tidak ikut: tetap Gemma, tanpa gambar.
* Matikan untuk sesi ini: `/vision auto off`. Nyalakan: `/vision auto on`.
  Cek status: `/vision auto`.

## Yang terjadi

1. Gambar hanya dibaca (tidak diubah), dikecilkan ke sisi terpanjang
   1024 px dengan Pillow (kalau Pillow tidak ada: file dikirim apa adanya,
   maksimal 4 MB), lalu dikirim sebagai base64 ke
   `http://localhost:1235/v1/chat/completions` (alamat dari `models.json`).
2. Setiap `/vision` berdiri sendiri, tanpa riwayat, supaya context 4096 token
   model vision tidak penuh.
3. Jawaban maksimal 1024 token. Atur di `src/orchestrator/vision_commands.py`
   (`MAX_IMAGE_SIDE`, `MAX_TOKENS`, `MAX_IMAGES`) kalau perlu.

## Kalau gagal

* `Model '...' is not downloaded`: id di profil `vision` salah. Cek dengan
  `lms ls`, lalu perbaiki `profiles.vision.model` di `config/models.json`.
* `Vision dibatalkan: model vision belum siap`: LM Studio tidak jalan atau
  model gagal dimuat. Coba `/model use vision`.
* `/model auto off` membuat `/vision` tidak mengganti model; muat model vision
  sendiri dulu.
* Tanpa `config/models.json`, `/vision` memakai `model` dan `base_url` dari
  `config/vision_labeling.json`, tanpa ganti model otomatis.

## Jangan saat training

Memuat model vision memakai VRAM. Jangan pakai `/vision` saat training GPU
(Task 1) sedang berjalan.
