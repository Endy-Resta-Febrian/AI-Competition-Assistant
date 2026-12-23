# Agent Core & Orchestration Architecture

**Checkpoint:** 2026-11-09
**Project:** AI Competition Assistant
**Status:** Implemented and manually tested with LM Studio.

> **Pembaruan 2026-12-23.** Isi dokumen ini mencatat kondisi pada checkpoint di atas. Sejak itu:
>
> - Orchestrator juga menyalakan tool baca-saja untuk Stage 9 sampai 19 dan [tool CSV](../agent_data_tools.md).
> - Model per tugas dan perpindahannya diatur di `config/models.json` ([panduan](../model_switching.md)).
> - Agent juga dipakai di [halaman chat](../ui/CHAT.md), dengan tool baca folder dan tool pengetahuan Stage 16.
> - Training dan submission tetap dijalankan pengguna lewat perintah, bukan oleh Agent.

## 1. Purpose

Agent Core memungkinkan AI Competition Assistant menerima instruksi, menentukan tools yang diperlukan, menjalankan tools tersebut, membaca hasilnya, dan menghasilkan jawaban akhir.

Agent dipisahkan dari chatbot utama agar konfigurasi model, client, riwayat percakapan, dan mekanisme eksekusinya dapat dikelola secara independen.

Agent Core & Orchestration merupakan nama lingkup pekerjaan teknis internal, bukan klaim mengenai judul resmi Stage 5 dalam roadmap 18 tahap.

## 2. High-Level Architecture

```text
CLI
 |
 +-- Main Chat
 |    |
 |    +-- ConversationManager
 |    |
 |    +-- Primary LLM Client
 |         |
 |         +-- Qwen2.5-Coder 7B
 |
 +-- Agent Commands
      |
      +-- AgentLoop
      |    |
      |    +-- Agent LLM Client
      |    |    |
      |    |    +-- Gemma 4 E2B
      |    |
      |    +-- ToolRegistry
      |         |
      |         +-- inspect_csv
      |         +-- inspect_directory
      |         +-- get_project_status
      |
      +-- Agent History
      |
      +-- Agent Tool Trace
```
## 3. Core Components

### 3.1 Tool Registry

File: `src/agent/tools.py`

Class utama:
- `ToolDefinition`
- `ToolRegistry`

Responsibilities:
- Mendaftarkan tools yang diizinkan.
- Memvalidasi nama dan argumen tools.
- Memvalidasi parameter berdasarkan schema.
- Membatasi akses filesystem berdasarkan allowed roots.
- Mengeksekusi handler yang terdaftar.
- Menerapkan pemeriksaan persetujuan untuk operasi yang memerlukannya.

Default tools:

| Tool | Fungsi | Akses |
|---|---|---|
| `inspect_csv` | Memeriksa metadata CSV | Read-only |
| `inspect_directory` | Menghitung file berdasarkan ekstensi | Read-only |
| `get_project_status` | Membaca metadata konfigurasi | Read-only |

`inspect_csv` menghasilkan jumlah baris, jumlah kolom, nama kolom, lokasi file, dan ukuran file.

`inspect_directory` hanya memeriksa direktori langsung dan tidak melakukan recursive scanning.

### 3.2 Agent Loop

File: `src/agent/loop.py`

Class utama: `AgentLoop`

Responsibilities:
1. Menerima permintaan pengguna.
2. Menggabungkan system prompt dan conversation history.
3. Mengirim pesan dan tool schemas ke model.
4. Memvalidasi structured tool calls.
5. Mengeksekusi tools melalui ToolRegistry.
6. Mengirim hasil tools kembali ke model.
7. Menghasilkan jawaban akhir.
8. Menyimpan conversation history dan execution trace.

Execution limits:

| Parameter | Nilai |
|---|---:|
| `max_steps` | 6 |
| `max_tool_calls` | 8 |
| `max_turns` | 10 |
| `max_tool_result_chars` | 12000 |
| `temperature` | 0.2 |

AgentLoop menangani invalid JSON, unknown tools, duplicate call IDs, error eksekusi, batas langkah, serta pemotongan hasil tool.

### 3.3 Message Contract

File: `src/router/message_contract.py`

Fungsi utama: `normalize_chat_messages()`

Mendukung roles:
- `system`
- `user`
- `assistant`
- `tool`

Mendukung structured tool calls, function arguments, tool call IDs, dan tool results.

### 3.4 LLM Client Factory

File: `src/router/factory.py`

Fungsi utama: `create_llm_client()`.

Factory mendukung:
- `lm_studio`
- `ollama`

Factory memvalidasi provider, local base URL, nama model, dan timeout.

### 3.5 LM Studio Structured Completion

File: `src/router/lm_studio_client.py`

Menyediakan structured chat completion untuk kebutuhan tool calling Agent, sambil mempertahankan metode chat yang digunakan chatbot utama.

### 3.6 Application Orchestrator

File: `src/orchestrator/app.py`

Class utama: `CompetitionAssistant`.

Mengintegrasikan:
- Chatbot utama.
- AgentLoop.
- Agent client.
- ToolRegistry.
- CLI commands.
- Conversation history.
- Tool execution trace.

## 4. Model Configuration

Konfigurasi yang diamati pada checkpoint:

| Setting | Value |
|---|---|
| Environment | `local` |
| Chat Provider | `lm_studio` |
| Chat Model | `qwen2.5-coder-7b-instruct` |
| Agent Enabled | `true` |
| Agent Provider | `lm_studio` |
| Agent Model | `google/gemma-4-e2b` |
| Cloud Fallback | `false` |

Lokasi konfigurasi: `config/app.json`.

Model chatbot dan Agent menggunakan konfigurasi client yang terpisah.

## 5. CLI Commands

| Command | Description |
|---|---|
| `/status` | Menampilkan status aplikasi |
| `/agent <prompt>` | Mengirim permintaan ke Agent |
| `/agent` | Memulai multiline Agent input |
| `/agent-history` | Menampilkan riwayat Agent |
| `/agent-reset` | Menghapus riwayat Agent |
| `/quit` | Keluar dari aplikasi |

## 6. Conversation History

Agent mempunyai conversation history tersendiri.

Penyimpanan saat ini menggunakan in-memory history.

Konsekuensinya:
- History tersedia selama aplikasi berjalan.
- `/agent-history` menampilkan percakapan dan tool results.
- `/agent-reset` menghapus history dan trace Agent.
- Restart aplikasi menghapus history yang tersimpan di memori.

Persistent history belum diimplementasikan.

## 7. Tool Execution Flow

Alur eksekusi Agent:

```text
User Request
     |
     v
AgentLoop
     |
     v
Send Request + Tool Schemas
     |
     v
Agent Model
     |
     v
Tool Call Decision
     |
     v
ToolRegistry Validation
     |
     v
Tool Execution
     |
     v
Tool Result
     |
     v
Agent Model
     |
     v
Final Response
```
## 8. Security and Execution Boundaries

Agent menerapkan beberapa mekanisme pembatasan:

- Tool allowlist.
- Argument validation.
- Filesystem allowed roots.
- Path resolution.
- Tool execution limits.
- Tool result size limits.
- Approval callback untuk operasi yang memerlukan konfirmasi.

Default tools saat ini hanya memiliki akses read-only.

Detail pembatasan keamanan dijelaskan dalam:

`docs/agent/SECURITY.md`

## 9. Provider Compatibility

LLM Client Factory mendukung dua provider:

- LM Studio.
- Ollama.

Namun, Agent saat ini secara eksplisit membutuhkan client yang menyediakan metode `chat_completion()`.

Integrasi Agent yang sudah diuji secara langsung menggunakan:

| Komponen | Konfigurasi |
|---|---|
| Provider | LM Studio |
| Agent Model | google/gemma-4-e2b |
| Primary Chat Model | qwen2.5-coder-7b-instruct |

Ollama Agent integration belum dinyatakan lulus pengujian.

## 10. Testing and Validation

Test modules yang berkaitan dengan Agent:

| Test File | Coverage |
|---|---|
| `tests/test_agent_tools.py` | Tool Registry dan default tools |
| `tests/test_agent_loop.py` | Agent execution loop |
| `tests/test_agent_cli.py` | Integrasi CLI |
| `tests/test_agent_message_contract.py` | Structured message contract |
| `tests/test_lm_studio_structured_completion.py` | Structured completion LM Studio |

Hasil full project regression terakhir:

```text
Ran 787 tests in 43.342s

OK
```

Pengujian manual melalui CLI meliputi:

- Direct Agent request.
- Project status inspection.
- CSV inspection.
- Directory inspection.
- Multiple sequential tool calls.
- Conversation history.
- Conversation reset.
- External filesystem path rejection.
- Parent-directory traversal rejection.
- Directory rejection by CSV inspector.
- Valid CSV inspection setelah perbaikan error handling.

Dataset yang digunakan:

`data/raw/winequality-red.csv`

Hasil pemeriksaan:

- Rows: 1599
- Columns: 12
- File size: 84199 bytes

## 11. Known Limitations

Hal-hal berikut belum diimplementasikan atau belum disertifikasi:

1. Persistent Agent history.
2. Integrasi Agent yang lebih luas dengan EDA.
3. Integrasi Agent dengan preprocessing.
4. Integrasi Agent dengan model training.
5. Integrasi Agent dengan model evaluation.
6. Integrasi Agent dengan submission workflow.
7. Ollama Agent execution.
8. Persistent audit logging.
9. Automated model memory management.
10. Formal adversarial security certification.

Keterbatasan tersebut tidak boleh dianggap sebagai fitur yang sudah tersedia.

## 12. Development Principles

Pengembangan Agent mempertahankan prinsip:

- Local-first AI.
- Cloud fallback disabled by default.
- Explicit tool registration.
- Strict argument validation.
- Filesystem access restriction.
- Bounded execution.
- Separation of chatbot and Agent responsibilities.
- Preservation of legacy competition workflows.

Agent Core merupakan infrastruktur pendukung yang nantinya dapat digunakan lintas fase roadmap AI Competition Assistant v3.0.

Pengembangan berikutnya harus memperluas kemampuan Agent tanpa merusak workflow kompetisi yang sudah ada.
