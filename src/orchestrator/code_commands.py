"""The /code command: write a script on the tested project modules, run it, and repair its errors.

    /code --train train.csv --test test.csv --sample-submission contoh.csv --target label Buat model dan submission
    /code lanjutkan, tambah fitur rasio harga dan luas
"""

from pathlib import Path

from src.code_assistant import history, loop, prompt
from src.orchestrator.model_commands import ensure_task_model
from src.orchestrator.reason_commands import ReasonCommandError, _take_value
from src.router.factory import create_llm_client
from src.run_log import tracker

TABLE_OPTIONS = {"--train": "train", "--test": "test", "--sample-submission": "sample_submission"}
MANY_OPTIONS = {"--table": "extra", "--key": "keys", "--until": "until"}      # may be given more than once
NUMBER_OPTIONS = {"--rounds": (0, 6), "--timeout": (1, 1440)}
ANSWER_SECONDS = 900        # a 9B model that is partly on the CPU needs minutes for a script

CODE_HELP = """Perintah /code: model menulis skrip pendek dari modul proyek yang sudah dites, menjalankannya, lalu memperbaiki errornya.
  /code --train FILE [opsi] PERMINTAAN
  /code lanjutkan PERUBAHAN    Ubah skrip terakhir yang berhasil; data dan target sama, skornya dibandingkan
Opsi (ditulis sebelum permintaan):
  --train FILE               Data latih (csv, tsv, xlsx, xls, parquet), wajib kecuali saat melanjutkan
  --test FILE                Data test, wajib kalau mau submission
  --sample-submission FILE   Contoh format submission
  --table FILE               Tabel tambahan yang disambungkan ke train dan test, boleh diulang
  --key TABEL=KOLOM          Kolom kunci tabel tambahan, kalau tidak ketemu otomatis
  --until TABEL=KOLOM        Ringkas hanya baris sebelum tanggal ini di train, atau TABEL=semua untuk semua baris
  --target KOLOM             Kolom jawaban
  --id KOLOM                 Kolom ID
  --rounds N                 Batas perbaikan otomatis (bawaan 3)
  --timeout MENIT            Batas waktu untuk semua data (bawaan 30)
  --continue                 Sama dengan menulis "lanjutkan" di awal permintaan
  --from FOLDER              Lanjutkan hasil tertentu di artifacts\\code, bukan yang terakhir
  --sample-only              Coba di sampel saja, jangan jalankan di semua data
Contoh:
  /code --train train.csv --target harga Bandingkan semua model dengan metrik mae
  /code --train train.csv --test test.csv --sample-submission contoh.csv --target label Buat submission dengan macro_f1
  /code --train train.csv --table transaksi.csv --table produk.csv --target label Bandingkan semua model
Hasil ada di artifacts\\code\\TANGGAL_NAMA: notebook.ipynb, notebook_kaggle.ipynb, script.py, output.txt, submission.csv. Data asli hanya dibaca."""


class CodeCommandError(ValueError):
    """Bad /code input, shown to the user as one line."""


class CodeFailed(RuntimeError):
    """No round worked; src/run_log keeps this as the error of the run."""


def parse_code_arguments(arguments):
    """Return a dictionary of options and the request. Options come first."""
    options = {"tables": {}, "target": None, "id_column": None, "rounds": 3, "timeout": 30, "sample_only": False,
               "continue": False, "from": None, "extra": [], "keys": [], "until": []}
    rest = (arguments or "").strip()
    seen = set()
    while rest.startswith("--"):
        name, _, rest = rest.partition(" ")
        if name in seen and name not in MANY_OPTIONS:
            raise CodeCommandError(f"{name} hanya boleh sekali.")
        seen.add(name)
        if name == "--sample-only":
            options["sample_only"] = True
            rest = rest.strip()
            continue
        if name == "--continue":
            options["continue"] = True
            rest = rest.strip()
            continue
        if name not in (*TABLE_OPTIONS, *MANY_OPTIONS, *NUMBER_OPTIONS, "--target", "--id", "--from"):
            raise CodeCommandError(f"Opsi tidak dikenal: {name}")
        value, rest = _take_value(rest)
        rest = rest.strip()
        if not value or value.startswith("--"):
            raise CodeCommandError(f"{name} butuh nilai.")
        if name in TABLE_OPTIONS:
            options["tables"][TABLE_OPTIONS[name]] = value
        elif name in MANY_OPTIONS:
            options[MANY_OPTIONS[name]].append(value)
        elif name in NUMBER_OPTIONS:
            low, high = NUMBER_OPTIONS[name]
            if not value.isdecimal() or not low <= int(value) <= high:
                raise CodeCommandError(f"{name} harus angka {low} sampai {high}.")
            options[name[2:]] = int(value)
        elif name == "--from":
            options.update({"continue": True, "from": value})
        else:
            options["target" if name == "--target" else "id_column"] = value
    if "train" not in options["tables"] and history.CONTINUE_WORD.match(rest):
        options["continue"] = True
    if options["continue"]:
        rest = history.CONTINUE_WORD.sub("", rest, count=1)
    elif "train" not in options["tables"]:
        raise CodeCommandError("--train wajib diberikan. Contoh: /code --train train.csv --target harga Bandingkan semua model")
    if not rest:
        raise CodeCommandError("Permintaan kosong. " + (
            "Tulis apa yang harus diubah, misalnya: /code lanjutkan, tambah fitur rasio harga dan luas"
            if options["continue"] else "Tulis apa yang harus dikerjakan setelah opsi."))
    return options, rest


def continue_run(options, runs_dir):
    """The earlier run; its files, target and ID column are used where the user gave no new ones."""
    earlier = history.find(runs_dir, options["from"])
    options["tables"] = {**earlier.settings["tables"], **options["tables"]}
    for key in ("target", "id_column"):
        options[key] = options[key] or earlier.settings.get(key)
    options["old_keys"], options["old_until"] = earlier.settings.get("keys") or {}, earlier.settings.get("until") or {}
    return earlier


def read_tables(options):
    """{name: DataFrame}; the paths in ``options`` become absolute."""
    from src.code_assistant import tables
    from src.code_assistant.kit import read_table
    given = {}                  # a table of the earlier run may be replaced, but not two new ones with one name
    for text in options["extra"]:
        given[tables.table_name(Path(text).expanduser().resolve(), given)] = text
    options["tables"].update(given)
    options["keys"] = {**options.get("old_keys", {}), **tables.parse_keys(options["keys"])}
    options["until"] = {**options.get("old_until", {}), **tables.parse_until(options["until"])}
    frames = {}
    for name, text in options["tables"].items():
        path = Path(text).expanduser().resolve()
        if not path.is_file():
            raise CodeCommandError(f"File tidak ditemukan: {text}")
        frames[name] = read_table(path)
        if frames[name].empty:
            raise CodeCommandError(f"File kosong: {text}")
        options["tables"][name] = str(path)
    if options["target"] and options["target"] not in frames["train"].columns:
        raise CodeCommandError(f"Target '{options['target']}' tidak ada di data latih. "
                               f"Kolom: {list(frames['train'].columns)}")
    if options["id_column"] and not any(options["id_column"] in frame.columns for frame in frames.values()):
        raise CodeCommandError(f"Kolom ID '{options['id_column']}' tidak ada di data.")
    if not options["id_column"] and {"test", "sample_submission"} <= set(frames):
        first = frames["sample_submission"].columns[0]
        if first in frames["test"].columns and frames["test"][first].is_unique:
            options["id_column"] = first
    return frames


def join_tables(options, frames):
    """Put the columns of the extra tables in train and test. Returns the notes about the connections."""
    from src.code_assistant import tables
    names = [name for name in frames if name not in tables.MAIN]
    if not names:
        if options["keys"] or options["until"]:
            raise CodeCommandError("--key dan --until hanya untuk tabel yang diberikan dengan --table.")
        return []
    links = tables.Links(frames.__getitem__, names, options["target"], options["keys"], options["until"],
                         "test" in frames)
    for side in ("train", "test"):
        if side in frames:
            frames[side] = links.attach(frames[side], side)
    return links.notes


def _explain_missing_test(train):
    """Say before the model starts that there will be no submission, and how to get one."""
    print("Tanpa --test: model hanya dibandingkan, submission tidak dibuat.")
    beside = Path(train).with_name("test.csv")
    if beside.is_file() and beside != Path(train):
        print(f'Ada test.csv di folder yang sama. Untuk submission tambahkan: --test "{beside}"')


def _mention_other_tables(options):
    """The user may not know that files next to the training table can be used too."""
    used = {Path(p) for p in options["tables"].values()}
    folder = Path(options["tables"]["train"]).parent
    others = [p.name for p in sorted(folder.glob("*.csv")) if p not in used
              and not any(word in p.stem.lower() for word in ("submission", "train", "test"))]
    if others and len(others) <= 10:
        print(f"File lain di folder yang sama tidak dipakai: {', '.join(others)}. Tabel tambahan disambungkan dengan --table FILE")


def _client(assistant):
    config = dict(assistant.config["llm"])
    config["timeout_seconds"] = max(float(config.get("timeout_seconds", 0)), ANSWER_SECONDS)
    return create_llm_client(config)


def _remember(assistant, request, result):
    """A follow-up question in the chat knows what was run and what came out."""
    history = getattr(getattr(assistant, "conversation", None), "_history", None)
    if not isinstance(history, list):
        return
    code = (result.folder / "script.py").read_text(encoding="utf-8")
    history.append({"role": "user", "content": f"[/code] {request}"})
    history.append({"role": "assistant", "content":
                    f"```python\n{code}```\nKeluaran program:\n{result.output[-2000:]}"})
    del history[:-2 * getattr(assistant.conversation, "max_turns", 10)]


def _report(result, sample_only, notebook=None, note=""):
    folder = result.folder
    if result.ok:
        if sample_only:
            print("\n" + result.output)
        place = folder / loop.SAMPLE_FOLDER if sample_only else folder
        print(f"\nSelesai setelah {result.attempts} percobaan" + (" (hanya sampel, bukan skor akhir)." if sample_only else "."))
        if (place / "submission.csv").is_file():
            print(f"Submission : {place / 'submission.csv'}")
        print(f"Skrip      : {folder / 'script.py'}")
        if notebook:
            print(f"Notebook   : {notebook}")
        if notebook and (folder / "notebook_kaggle.ipynb").is_file():
            print(f"Untuk Kaggle: {folder / 'notebook_kaggle.ipynb'}")
        if note:
            print(note)
        print("Skrip ditulis model kecil: baca dulu sebelum memakai hasilnya.")
        print("Mau mengubahnya? /code lanjutkan, lalu tulis perubahannya.")
        return
    print(f"\nCode belum berhasil setelah {result.attempts} percobaan. Semua percobaan dan errornya: {folder / 'percobaan'}")
    print("Coba permintaan yang lebih sederhana, sebut nama kolomnya, atau tambah --rounds.")


def run_code(assistant, arguments, ask=None, runs_dir=None):
    """Run one /code request. Returns a CodeResult, or None when nothing ran."""
    if not (arguments or "").strip() or arguments.strip() in ("help", "-h", "--help"):
        print(CODE_HELP)
        return None
    try:
        options, request = parse_code_arguments(arguments)
        earlier = continue_run(options, runs_dir or loop.RUNS_DIR) if options["continue"] else None
        if earlier:
            print(f"\nMelanjutkan: {earlier.folder}")
        print("\nMembaca data...")
        frames = read_tables(options)
        notes = join_tables(options, frames)
        for note in notes:
            print(f"[catatan] {note}")
        if not notes:
            _mention_other_tables(options)
    except (CodeCommandError, ReasonCommandError, OSError, ValueError, ImportError) as error:
        print(f"\nCode error: {error}")
        return None
    data_text = prompt.describe_data(frames, options["target"], options["id_column"], notes)
    sample = loop.SAMPLE_ROWS if options["sample_only"] or len(frames["train"]) > loop.SAMPLE_ROWS else None
    if "test" not in frames:
        _explain_missing_test(options["tables"]["train"])
    del frames                      # the script loads its own copy; both together may not fit in memory

    switch = ensure_task_model(assistant, "code")
    if switch is not None and not switch.ok:
        print("Code dibatalkan: model kode belum siap. Cek LM Studio atau /model use code.")
        return None
    try:
        ask = ask or _client(assistant).chat_messages
        saved = {key: options[key] for key in ("tables", "target", "id_column")}
        saved.update({key: options[key] for key in ("keys", "until") if options[key]})
        if earlier:
            saved["continued_from"] = str(earlier.folder)
        folder = loop.create_folder(request, saved, runs_dir)
        settings = {"output": str(folder), "target": options["target"], "model": assistant.config["llm"]["model"]}
        with tracker.Track("/code", [arguments], settings) as track:
            result = loop.write_and_run(
                ask, request, data_text, list(options["tables"]), folder, repairs=options["rounds"], sample=sample,
                sample_only=options["sample_only"], full_timeout=options["timeout"] * 60,
                earlier=(earlier.settings.get("request", ""), earlier.code, earlier.output) if earlier else None)
            if not result.ok:
                track.settings["error"] = result.error_type
                raise CodeFailed(f"Belum berhasil setelah {result.attempts} percobaan: {result.error_type}")
            elif options["sample_only"]:
                track.settings.pop("output")        # a score on a sample does not belong in the table
    except CodeFailed:
        pass
    except KeyboardInterrupt:
        print("\nCode dihentikan.")
        return None
    except Exception as error:      # the model or LM Studio failed; keep the assistant alive
        print(f"\nCode error: {error}")
        return None
    notebook, note = None, ""
    if result.ok and not options["sample_only"]:
        print("\nMembuat notebook...")
        try:
            notebook, note = loop.write_notebook(result.folder)
        except KeyboardInterrupt:
            note = "[catatan] Pembuatan notebook dihentikan; hasil lain sudah tersimpan."
        except OSError as error:
            note = f"[catatan] Notebook tidak bisa dibuat: {error}"
    _report(result, options["sample_only"], notebook, note)
    if result.ok and earlier and not options["sample_only"]:
        difference = history.compare(earlier.folder, result.folder)
        if difference:
            print(f"\nDibanding sebelumnya. {difference}")
    if result.ok:
        _remember(assistant, request, result)
    return result


def handle_code_command(assistant, arguments):
    return run_code(assistant, arguments)
