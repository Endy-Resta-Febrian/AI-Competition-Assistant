"""Glue between the CLI assistant and the per-task model switcher.

Every function here is a no-op when the assistant has no ``model_switcher``
attribute (no config/models.json, or tests that build the assistant with
``__new__``), so behaviour without models.json is exactly as before.
"""

from src.router.model_manager import (
    TASKS,
    ModelSwitcher,
    apply_profiles_to_app_config,
    describe,
    format_status,
    load_models_config,
)

MODEL_HELP = """Perintah /model:
  /model                Profil model per tugas dan model yang sedang dimuat
  /model use TUGAS      Muat model untuk TUGAS (agent, code, vision, embedding)
                        dan bongkar model besar lainnya
  /model unload         Bongkar semua model (kecuali embedding dan keep_loaded)
  /model auto on|off    Nyalakan/matikan ganti model otomatis (sesi ini saja)
Profil diatur di config/models.json."""


def setup_model_switching(app_config, path=None):
    """Return (app_config, switcher). Without models.json: (app_config unchanged, None)."""
    try:
        models_config = load_models_config(path)
    except (OSError, ValueError) as error:
        print(f"[model] config/models.json diabaikan: {error}")
        return app_config, None
    if models_config is None:
        return app_config, None
    return apply_profiles_to_app_config(app_config, models_config), ModelSwitcher(models_config)


def ensure_task_model(assistant, task):
    """Called before a task talks to the model. Prints one line; never raises."""
    switcher = getattr(assistant, "model_switcher", None)
    if switcher is None or not switcher.auto_switch:
        return None
    result = switcher.ensure(task)
    if result.action != "already_loaded" or result.unloaded:
        print(describe(result))
    return result


def handle_model_command(assistant, arguments):
    switcher = getattr(assistant, "model_switcher", None)
    if switcher is None:
        print("config/models.json belum ada, jadi ganti model per tugas tidak aktif.")
        return
    parts = arguments.split()
    if not parts or parts[0] == "status":
        print(format_status(switcher.status()))
        return
    if parts[0] == "use" and len(parts) == 2:
        print(describe(switcher.ensure(parts[1])))
        return
    if parts[0] == "unload" and len(parts) == 1:
        try:
            unloaded = switcher.unload_all()
        except Exception as error:  # report, keep the CLI alive
            print(f"[model] Gagal membongkar model: {error}")
            return
        print(f"[model] Dibongkar: {', '.join(unloaded) if unloaded else 'tidak ada'}")
        return
    if parts[0] == "auto" and len(parts) == 2 and parts[1] in ("on", "off"):
        switcher.config["auto_switch"] = parts[1] == "on"
        print(f"[model] Auto switch {'aktif' if parts[1] == 'on' else 'mati'} untuk sesi ini.")
        return
    print(MODEL_HELP)
    print(f"Tugas yang dikenal: {', '.join(TASKS)}")
