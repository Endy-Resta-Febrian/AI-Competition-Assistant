"""Slash commands that hand their arguments to the command line of a stage."""

import importlib
import shlex
from typing import NamedTuple

from src.run_log import tracker


class StageCommand(NamedTuple):
    label: str
    module: str      # imported only when the command runs
    function: str
    usage: str


STAGE_COMMANDS = {
    "multimodal": StageCommand(
        "Multimodal pipeline",
        "src.multimodal.multimodal_pipeline",
        "main",
        "Gunakan: /multimodal SOURCE --output FOLDER "
        "[--modality MODALITY=COL] [--id-column ID] "
        "[--label-column LABEL] [--split-column SPLIT] "
        "[--sample-submission CSV] [--neural auto|on|off]",
    ),
    "model_discovery": StageCommand(
        "Model discovery",
        "src.model_discovery.__main__",
        "run",
        "Gunakan: /model-discovery report --modality MODALITY --task TASK "
        "[--num-samples N] [--policy POLICY.json] [--online] "
        "[--output-dir FOLDER]  (juga: discover, assess, policy, hardware)",
    ),
    "model_recommendation": StageCommand(
        "Model recommendation",
        "src.model_recommendation.cli",
        "main",
        "Gunakan: /model-recommend report --modality MODALITY --task TASK "
        "[--policy POLICY.json] [--online] --output-dir FOLDER  "
        "(juga: recommend, decide, verify, evidence, families, baselines)",
    ),
    "model_installation": StageCommand(
        "Model installation",
        "src.model_installation.cli",
        "main",
        "Gunakan: /model-install preflight --decision FOLDER --models-dir FOLDER  "
        "(juga: report, download, register, list, check, verify, usage, remove, clean). "
        "Unduhan hanya dengan: download ... --online --execute",
    ),
    "shared_training": StageCommand(
        "Shared training",
        "src.shared_training.cli",
        "main",
        "Gunakan: /shared-training plan --run FOLDER  "
        "(juga: template, validate, init, split, leakage, evaluate, run, resume, stop, status, "
        "repeat, compare, report). Pelatihan hanya lewat run --runner paket.modul:fungsi",
    ),
    "prediction_submission": StageCommand(
        "Prediction submission",
        "src.prediction_submission.cli",
        "main",
        "Gunakan: /submission plan --prediction FOLDER  "
        "(juga: template, from-source, validate, init, check, run, resume, status, stop, determinism, "
        "map-propose, map-check, map-build, validate-submission, validate-file, blend-plan, blend-build, "
        "ledger-add, ledger-event, ledger-show, ledger-verify, report). "
        "Prediksi hanya lewat run --loader paket.modul:fungsi; tidak ada unggahan",
    ),
    "experiments": StageCommand(
        "Experiments",
        "src.experiment_management.cli",
        "main",
        "Gunakan: /experiments scan --registry FOLDER  "
        "(juga: env, register, sync, tag, note, list, show, verify, manifest, verify-manifest, "
        "reproduce-steps, notebook, notebook-check, lineage, query, stale, report). "
        "Notebook hanya ditulis, tidak pernah dijalankan; tidak ada jaringan",
    ),
    "knowledge": StageCommand(
        "Knowledge",
        "src.knowledge_management.cli",
        "main",
        "Gunakan: /knowledge status --graph FOLDER [--vault FOLDER]  "
        "(juga: build, check, show, vault, vault-verify, notes, sync, guard, find, lineage, path, report, "
        "graphify-prepare). Teks '## My notes' Anda tidak pernah ditimpa; Graphify tidak pernah dijalankan; "
        "tidak ada jaringan",
    ),
    "crosstest": StageCommand(
        "Crosstest",
        "src.cross_testing.cli",
        "main",
        "Gunakan: /crosstest status [--fixtures FOLDER] [--run FOLDER]  "
        "(juga: list, show, coverage, make, check, run, results, guard, matrix, compare, report, sweep). "
        "Jawaban tes hanya dibaca langkah skor; tidak ada jaringan",
    ),
    "ui": StageCommand(
        "UI",
        "src.ui.cli",
        "main",
        "Gunakan: /ui status  (juga: selftest, overview, datasets, dataset, competitions, families, installed, "
        "check-model, hardware, runs, run-status, experiments, knowledge, crosstest, serve). "
        "serve membuka http://127.0.0.1:8765/ dan berhenti dengan Ctrl+C; tanpa --allow-run hanya membaca",
    ),
    "log": StageCommand(
        "Log",
        "src.run_log.__main__",
        "main",
        "Gunakan: /log check --data FOLDER  "
        "(juga: list, show NOMOR, score NOMOR SKOR [--private SKOR], note NOMOR TEKS, report). "
        "Hasil di logs/run_log: percobaan.xlsx dan laporan_error.txt; tidak ada yang dikirim",
    ),
    "task": StageCommand(
        "Task",
        "src.task_intelligence.cli",
        "main",
        "Gunakan: /task understand --data FOLDER --context FILE --out FOLDER  "
        "(juga: map, context, build, show, train, predict, notebook, check-llm). Model hanya membaca teks lomba, "
        "tidak melihat isi data dan tidak membuat prediksi",
    ),
}

# These train or predict, so src/run_log keeps their score, settings and errors.
LOGGED = {"multimodal", "shared_training", "task"}


def split_arguments(raw_arguments):
    """Split a command line; backslashes of Windows paths are kept."""
    tokens = shlex.split(raw_arguments, posix=False)
    return [token.strip('"').strip("'") for token in tokens]


def run_stage_command(name, raw_arguments, **options):
    """Exit code of the stage, or None after a usage text or an error."""
    stage = STAGE_COMMANDS[name]

    if not raw_arguments:
        print(stage.usage)
        return None

    main = getattr(importlib.import_module(stage.module), stage.function)

    try:
        arguments = split_arguments(raw_arguments)
        if name in LOGGED:
            code = tracker.run(stage.module.removesuffix(".cli"), main, arguments, **options)
        else:
            code = main(arguments, **options)
    except SystemExit as exit_error:
        code = exit_error.code
    except Exception as error:
        print(f"\n{stage.label} error: {error}")
        return None

    if code not in (0, None):
        print(f"\n{stage.label} berhenti (kode {code}).")

    return code


class StageCommandsMixin:
    def run_multimodal(self, raw_arguments):
        """Phase 9.6: Stage 9 multimodal pipeline (writes only to --output)."""
        return run_stage_command("multimodal", raw_arguments)

    def run_model_discovery(self, raw_arguments):
        """Phase 10.6: Stage 10 model discovery (metadata only; offline unless --online)."""
        return run_stage_command("model_discovery", raw_arguments)

    def run_model_recommendation(self, raw_arguments):
        """Phase 11.6: Stage 11 model recommendation (offline; decide never downloads)."""
        return run_stage_command("model_recommendation", raw_arguments)

    def run_model_installation(self, raw_arguments):
        """Phase 12.6: Stage 12 model installation (offline unless download --online --execute)."""
        return run_stage_command("model_installation", raw_arguments)

    def run_shared_training(self, raw_arguments):
        """Phase 13.6: Stage 13 shared training (this command never trains by itself; a runner you name does)."""
        return run_stage_command("shared_training", raw_arguments)

    def run_prediction_submission(self, raw_arguments):
        """Phase 14.6: Stage 14 prediction and submission (local files only; a loader you name predicts, nothing is uploaded)."""
        return run_stage_command("prediction_submission", raw_arguments)

    def run_experiments(self, raw_arguments):
        """Phase 15.6: Stage 15 experiment management (local files only; notebooks are written, never run)."""
        return run_stage_command("experiments", raw_arguments)

    def run_knowledge(self, raw_arguments):
        """Phase 16.6: Stage 16 knowledge management (local files only; your notes are kept; Graphify is never run)."""
        return run_stage_command("knowledge", raw_arguments)

    def run_crosstest(self, raw_arguments):
        """Phase 17.6: Stage 17 cross-dataset and cross-modality testing (local files only; test answers are read by the score step only)."""
        return run_stage_command("crosstest", raw_arguments)

    def run_ui(self, raw_arguments):
        """Phase 18.6: Stage 18 user interface (local 127.0.0.1; serve is read-only unless --allow-run, which starts only the Stage 17 commands in new folders)."""
        return run_stage_command("ui", raw_arguments)

    def run_log(self, raw_arguments):
        """Check the computer and data, list the logged runs, and write the error report (local files only)."""
        return run_stage_command("log", raw_arguments)

    def run_task(self, raw_arguments):
        """Phase 19: multi-table task intelligence. Code maps the tables; the main model (Qwen) only reads the competition text."""
        return run_stage_command(
            "task", raw_arguments, client=getattr(self, "client", None)
        )
