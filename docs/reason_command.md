# Berpikir dan menulis: `/reason`

`/reason` bertanya ke model reasoning lokal (profil `reasoning` di
`config/models.json`, misalnya `qwen3-4b-instruct-2507`). Model hanya
**berpikir dan menulis** dari teks yang kamu berikan. Ia tidak punya tool, tidak
membuka file lain, dan tidak menjalankan apa pun. Untuk bekerja di data pakai
`/agent`.

Prasyarat: profil `reasoning` ada di `config/models.json`. Profil ini tidak ada
di konfigurasi bawaan repo. Unduh modelnya di LM Studio, cek id-nya dengan
`lms ls`, lalu tambahkan blok ini di dalam `"profiles"`:

```json
"reasoning": {
    "model": "qwen3-4b-instruct-2507",
    "context_length": null,
    "description": "Berpikir dan menulis (/reason)"
}
```

## Cara pakai

```
/reason Jelaskan kenapa kelas klaim_hilang sulit diprediksi
/reason --file reports\eda\laporan.md Rangkum temuan utamanya
/reason --md ringkasan_eda --file reports\eda\laporan.md Buat ringkasan eksekutif
/reason --md rencana Susun rencana eksperimen 3 langkah untuk kelas tidak seimbang
/reason                                  (bantuan)
```

* `--file PATH` (maks 3) memasukkan isi file teks sebagai bahan. Format: md,
  txt, csv, tsv, json, log, py, yaml. File hanya dibaca. File di atas 2 MB
  ditolak. Isi dipotong (6000 karakter per file, 9000 total) supaya context
  model kecil tidak penuh, dan jawaban hanya berdasar bagian awal bila dipotong.
  Pesan peringatan muncul saat itu terjadi.
* `--md NAMA` juga menyimpan jawaban ke `reports\notes\NAMA.md`. Nama
  dibersihkan (huruf, angka, `_`, `-`) sehingga tidak bisa keluar dari folder.
  File yang sudah ada **tidak ditimpa**: catatan baru diberi akhiran waktu.
  Catatan memuat tanggal, model, nama file bahan (tanpa path), pertanyaan,
  dan jawaban.
* Pertanyaan ditulis **setelah** opsi. Opsi `--` di dalam pertanyaan tidak
  masalah.
* Jawaban masuk ke riwayat chat, jadi pertanyaan lanjutan di chat biasa tahu
  jawaban `/reason` (model dipindah kembali otomatis).

## Batasan

Model 4B bisa salah soal fakta dan angka. Pakai terutama untuk merangkum atau
menjelaskan teks yang kamu berikan lewat `--file`, dan periksa angkanya. Catatan
`.md` tidak ditulis ke vault Obsidian (Stage 16): salin sendiri yang layak ke
`## My notes`, karena `guard` vault menjaga isi vault tetap terverifikasi.

## Kalau gagal

* `Profil 'reasoning' tidak ada`: tambahkan blok di bagian Prasyarat.
* `Model '...' is not downloaded`: cek id dengan `lms ls`, perbaiki di `models.json`.
* `/model auto off` membuat `/reason` tidak mengganti model; muat dulu dengan
  `/model use reasoning`.

Jangan pakai saat training GPU (Task 1) berjalan.
