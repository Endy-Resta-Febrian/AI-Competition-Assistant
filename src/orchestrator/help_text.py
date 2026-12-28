"""The text of ``/help``. The chat page reads the command descriptions from it."""

HELP_TEXT = """

Perintah:

  /help                       Menampilkan bantuan

  /status                     Memeriksa koneksi dan model lokal

  /history                    Melihat riwayat percakapan sesi ini

  /reset                      Menghapus riwayat percakapan sesi ini

  /inspect PATH               Memeriksa CSV atau isi folder

  /eda PATH                   Menjalankan EDA
  /dataset-intelligence PATH Menjalankan analisis dataset terpadu
  /dataset-intelligence PATH --target COLUMN --task-type TYPE
                              TYPE: classification atau regression

  /eda PATH --target COLUMN [--task-type TYPE]
                              Menjalankan EDA dengan target; TYPE wajib
                              untuk target berupa angka

  /regression PATH --target COLUMN

                              Menjalankan ML regression lengkap

  /multimodal SOURCE --output FOLDER [opsi]
                              Pipeline multimodal Stage 9 (fusi + submission)
  /model-discovery report|discover|assess|policy|hardware [opsi]
                              Model discovery Stage 10 (metadata, offline default)
  /model-recommend report|recommend|decide|verify|evidence|families|baselines [opsi]
                              Rekomendasi model Stage 11 (offline, tanpa unduh)
  /model-install preflight|report|download|register|list|check|verify|usage|remove|clean [opsi]
                              Instalasi model Stage 12 (unduh hanya dengan --online --execute)
  /shared-training template|validate|init|plan|split|leakage|evaluate|run|resume|stop|status|repeat|compare|report [opsi]
                              Training bersama Stage 13 (tidak melatih sendiri; pelatihan lewat runner)
  /submission template|from-source|validate|init|check|plan|run|resume|status|stop|determinism|map-propose|map-check|map-build|validate-submission|validate-file|blend-plan|blend-build|ledger-add|ledger-event|ledger-show|ledger-verify|report [opsi]
                              Prediksi dan submission Stage 14 (lokal, tanpa unggah; prediksi lewat loader)
  /experiments env|register|scan|sync|tag|note|list|show|verify|manifest|verify-manifest|reproduce-steps|notebook|notebook-check|lineage|query|stale|report [opsi]
                              Manajemen eksperimen dan notebook Stage 15 (lokal; notebook hanya ditulis, tidak dijalankan)
  /knowledge build|check|show|vault|vault-verify|notes|sync|guard|find|lineage|path|report|graphify-prepare|status [opsi]
                              Pengetahuan Stage 16: graf, vault Obsidian, catatan Anda aman (lokal; Graphify tidak dijalankan)
  /crosstest list|show|coverage|make|check|run|results|guard|matrix|compare|report|sweep|status [opsi]
                              Pengujian lintas dataset dan modalitas Stage 17 (lokal; jawaban tes hanya dibaca langkah skor)
  /ui status|selftest|overview|datasets|dataset|competitions|families|installed|check-model|hardware|runs|run-status|experiments|knowledge|crosstest|serve [opsi]
                              Antarmuka Stage 18 (lokal 127.0.0.1; serve hanya membaca, kecuali --allow-run untuk menjalankan job di folder baru)
  /task map|context|understand|build|show|train|predict|notebook|check-llm [opsi]
                              Multi-tabel: peta tabel dan relasi (kode), pemahaman task dari teks lomba (model utama/OmniCoder, JSON tervalidasi)
  /log check|list|show|score|note|report [opsi]
                              Catatan percobaan otomatis, cek GPU/paket/data, dan file laporan error (logs/run_log)
  /technical-evaluation PATH_TO_SPEC.json

                              Menjalankan evaluasi teknis kompetisi

  /ask                        Chat dengan model utama (OmniCoder)

  /agent                      Chat dengan AI Agent (Gemma)

  /agent-history              Melihat riwayat AI Agent

  /agent-reset                Menghapus riwayat AI Agent
  /model                      Profil model per tugas (lihat /model help)
  /model use TUGAS            Ganti model: agent, code, vision, embedding
  /vision GAMBAR PERTANYAAN   Tanya model vision (Qwen3-VL) tentang gambar
                              contoh: /vision gambar.png Apa isi gambar ini?
                              Pesan chat yang diawali path gambar juga otomatis ke vision
                              (matikan: /vision auto off; opsi lengkap: /vision)
  /reason PERTANYAAN          Tanya model reasoning (Qwen3 4B), tanpa tool
  /code --train FILE [opsi] PERMINTAAN
                              Model menulis skrip dari modul yang sudah dites, menjalankan, dan memperbaiki errornya
                              /code lanjutkan PERUBAHAN: ubah skrip terakhir dan bandingkan skornya
  /auto on|off                Deteksi otomatis path file di awal chat: gambar, md/txt/log, csv
                              /reason --md NAMA --file PATH PERTANYAAN: simpan ke reports/notes/NAMA.md

  /quit                       Keluar



Mode multiline:

  Tulis atau tempel prompt sebanyak yang diperlukan.

  /send                       Mengirim seluruh prompt sekaligus.

  /cancel                     Membatalkan prompt.



Contoh:

  /inspect dataset.csv

  /eda dataset.csv

  /eda dataset.csv --target income --task-type regression
     /dataset-intelligence dataset.csv
     /dataset-intelligence dataset.csv --target label --task-type classification

  /regression dataset.csv --target income

  /regression "D:\\data folder\\dataset.csv" --target income

"""
