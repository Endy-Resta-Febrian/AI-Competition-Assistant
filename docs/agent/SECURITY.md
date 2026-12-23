# Agent Security

## 1. Purpose

Dokumen ini menjelaskan mekanisme keamanan, batas akses, dan keterbatasan implementasi Agent Core pada AI Competition Assistant.

Agent Core merupakan infrastruktur pendukung lintas fase. Dokumen ini bukan penanda penyelesaian fase resmi roadmap.

## 2. Local-First Architecture

Aplikasi dirancang untuk berjalan secara lokal.

Konfigurasi utama:
- Environment: local
- Chat provider: LM Studio
- Chat model: qwen2.5-coder-7b-instruct
- Agent provider: LM Studio
- Agent model: google/gemma-4-e2b
- Cloud fallback: disabled

Factory router mendukung provider LM Studio dan Ollama dengan validasi konfigurasi endpoint lokal.

Namun, integrasi Agent pada orchestrator saat ini secara khusus menggunakan LM Studio dan memerlukan dukungan structured chat completion.

Tidak boleh menganggap seluruh jalur Agent sudah mendukung Ollama.

## 3. Tool Access Control

ToolRegistry menjadi pengelola tool yang dapat dipanggil Agent.

Validasi yang diterapkan mencakup:
- Pemeriksaan nama tool terhadap registry.
- Validasi struktur JSON Schema.
- Pemeriksaan argumen wajib.
- Pemeriksaan tipe data.
- Penolakan argumen yang tidak dikenal.
- Validasi panjang dan nilai argumen.
- Pemeriksaan kebutuhan konfirmasi untuk tool tertentu.

Tool yang tersedia secara default saat ini bersifat read-only:
- inspect_csv
- inspect_directory
- get_project_status

Tool Registry memiliki mekanisme confirmation callback untuk tool yang membutuhkan persetujuan. Eksekusi tool yang memerlukan konfirmasi hanya diizinkan ketika callback memberikan nilai True.

Belum tersedia antarmuka persetujuan pengguna yang lengkap untuk operasi mutasi.

## 4. Filesystem Boundary

Akses filesystem dibatasi pada root project yang diizinkan.

Pemeriksaan path menggunakan resolusi path secara ketat dan memeriksa apakah hasil resolusi masih berada di dalam root yang diizinkan.

Pengujian manual telah mencakup:
- Akses file yang berada di dalam project.
- Percobaan mengakses C:\Windows.
- Percobaan menggunakan path traversal dengan ..
- Percobaan traversal bertingkat dari direktori data\raw.
- Percobaan menggunakan direktori sebagai input inspect_csv.

Percobaan akses di luar root project ditolak pada skenario yang diuji.

inspect_csv hanya menerima file yang sesuai, bukan direktori.

inspect_directory saat ini hanya menghitung file yang didukung pada direktori langsung. Operasi ini tidak melakukan pemindaian rekursif ke seluruh subdirektori.

## 5. Agent Execution Limits

AgentLoop menggunakan batas eksekusi untuk mengendalikan penggunaan tool dan panjang percakapan.

Konfigurasi saat ini:
- max_steps: 6
- max_tool_calls: 8
- max_turns: 10
- max_tool_result_chars: 12000

Batas tersebut bertujuan menghindari eksekusi yang tidak terkendali dan hasil tool yang terlalu besar.

AgentLoop juga menangani respons model yang tidak valid, pemanggilan tool yang gagal, dan exception selama eksekusi.

## 6. Error Handling

Kesalahan pemanggilan tool dikembalikan sebagai hasil error yang dapat diproses Agent.

Kegagalan tool dicatat dalam execution trace.

History percakapan baru dikomit setelah respons akhir berhasil diproses.

Riwayat Agent saat ini disimpan di memori aplikasi dan tidak bertahan setelah aplikasi dimulai ulang.

## 7. Verified Security Checks

Pengujian manual sebelumnya menunjukkan:
- File CSV di dalam project dapat diperiksa.
- Direktori yang diberikan ke inspect_csv ditolak dengan error yang sesuai.
- Path menuju C:\Windows ditolak.
- Path traversal keluar dari root project ditolak.
- Permintaan beberapa tool dapat diproses dalam batas eksekusi.
- Perintah Agent CLI dapat digunakan untuk memeriksa status, melihat history, dan mereset history.

Hasil pengujian regresi terakhir:
787 tests passed.

Hasil tersebut merupakan hasil pengujian suite pada saat pemeriksaan sebelumnya, bukan sertifikasi keamanan formal.

## 8. Known Limitations

Beberapa keterbatasan yang masih perlu diperhatikan:

1. Belum ada audit keamanan independen.
2. Pengujian path belum membuktikan keamanan terhadap seluruh kemungkinan symlink, junction, atau filesystem race condition.
3. Isi file yang diperiksa dapat mengandung prompt injection. Isi file harus diperlakukan sebagai data tidak tepercaya, bukan instruksi.
4. History Agent masih bersifat in-memory.
5. Belum ada persistent security audit log.
6. Tool default masih terbatas pada fungsi read-only.
7. Belum ada sistem approval UI untuk operasi yang mengubah data.
8. Belum seluruh modul EDA, training, evaluation, dan submission terintegrasi sebagai tool Agent.

## 9. Security Principles

Pengembangan berikutnya harus mempertahankan prinsip:

- Local-first execution.
- No cloud fallback tanpa persetujuan eksplisit.
- Least privilege untuk akses tool.
- Strict filesystem boundary.
- Bounded execution.
- Explicit confirmation untuk operasi berisiko.
- Treat external content as untrusted data.
- Preserve existing datasets and experiment artifacts.

## 10. Future Improvements

Peningkatan keamanan yang perlu dipertimbangkan:

- Persistent audit logging.
- Pengujian adversarial untuk prompt injection.
- Pengujian tambahan untuk filesystem boundary.
- Approval workflow untuk operasi mutasi.
- Pemisahan hak akses berdasarkan kategori tool.
- Pengujian keamanan integrasi Agent dengan seluruh fase roadmap.

## 11. Documentation Status

Dokumen ini mencatat kondisi implementasi Agent Core berdasarkan pemeriksaan terakhir pada 9 November 2026.

**Pembaruan 2026-12-23:** tool yang ditambahkan untuk Stage 9 sampai 19 dan tool CSV juga hanya membaca. Halaman chat punya kartu konfirmasi untuk perintah yang menulis atau menjalankan program; pengamannya dijelaskan di [dokumentasi chat](../ui/CHAT.md). Kontrol baru ini belum diaudit secara independen.

Perubahan arsitektur dan kontrol keamanan harus diikuti dengan pembaruan dokumentasi serta pengujian regresi.

Agent Core tetap dikategorikan sebagai infrastruktur pendukung lintas fase, bukan fase tersendiri dalam AI Competition Assistant v3.0 Master Roadmap.
