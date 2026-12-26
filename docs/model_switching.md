# Ganti model LM Studio per tugas

VRAM hanya 6 GB, jadi hanya satu model besar yang dimuat sekaligus. Asisten
memuat model yang cocok untuk tiap tugas dan membongkar model besar lainnya.

## Satu tempat konfigurasi: `config/models.json`

| Profil      | Dipakai oleh                                   | Model awal                              |
|-------------|------------------------------------------------|-----------------------------------------|
| `agent`     | `/agent`                                       | `google/gemma-4-e2b`                    |
| `code`      | `/ask` dan chat biasa                          | `omnicoder-9b` (context 16384, gpu 0.6) |
| `vision`    | `/vision`, `src.vision.vlm_label_review`       | `qwen3-vl-8b-instruct` (context 4096)   |
| `embedding` | belum dipakai kode (disiapkan)                 | `text-embedding-nomic-embed-text-v1.5`  |

* Model id di `app.json` (`llm.model`, `agent.model`) dan di
  `vision_labeling.json` (`model`) **diambil dari profil ini** selama
  `models.json` ada. Hapus atau ganti nama `models.json` untuk kembali ke
  perilaku lama.
* Cek id yang benar dengan `lms ls`, lalu sesuaikan `model` di tiap profil.
* `context_length: null` berarti memakai bawaan LM Studio.
* `gpu` (opsional): bagian model yang ditaruh di GPU, `0`-`1`, `"max"` atau
  `"off"`. REST API LM Studio tidak punya pengaturan ini, jadi profil dengan
  `gpu` dimuat lewat `lms load MODEL --gpu X` (perlu perintah `lms`).
  Contoh: OmniCoder 9B Q4_K_S (5,35 GB) dengan `gpu: 0.6` dan context 16384
  muat di VRAM 6 GB; sisanya di RAM.
* Blok `<think>...</think>` dari model reasoning dibuang dari jawaban chat
  dan riwayat, supaya context tidak cepat penuh.
* `keep_loaded: true` berarti model itu tidak pernah dibongkar. Model
  embedding juga tidak pernah dibongkar.
* `auto_switch: false` mematikan pergantian otomatis (perintah `/model use`
  tetap jalan).

## Cara kerja

1. Sebelum `/agent`, `/ask`, chat biasa, atau review label gambar, asisten
   memeriksa model yang dimuat lewat REST API LM Studio (`/api/v1/models`).
2. Model besar lain dibongkar (`/api/v1/models/unload`), lalu model profil
   dimuat (`/api/v1/models/load`).
3. LM Studio versi lama tanpa API itu: cadangan `lms unload --all` lalu
   `lms load MODEL --yes`.
4. Kalau LM Studio tidak bisa dihubungi, asisten hanya mencetak peringatan;
   tidak ada yang crash.

Hanya alamat localhost yang diterima.

## Perintah

Di asisten (`python -m src.main` atau cara biasa kamu menjalankannya):

```
/model                 profil dan model yang sedang dimuat
/model use vision      muat model vision, bongkar yang lain
/model unload          bongkar semua (kecuali embedding/keep_loaded)
/model auto off        matikan ganti otomatis untuk sesi ini
```

Dari terminal:

```
python -m src.router.model_manager status
python -m src.router.model_manager use vision
python -m src.router.model_manager unload
```

Review label gambar sekarang memuat model vision sendiri. Pakai `--no-switch`
kalau model sudah kamu muat manual:

```
python -m src.vision.vlm_label_review --no-switch check --probe
```

## Tanya gambar: `/vision`

`/vision gambar.png pertanyaan` memuat profil `vision` lalu menjawab.
Lihat `docs/vision_chat.md`.

## Jangan saat training

Memuat model memakai VRAM. Jangan ganti model saat training GPU (Task 1)
sedang berjalan; pakai `/model auto off` atau tunggu training selesai.
