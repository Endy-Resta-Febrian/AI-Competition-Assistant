

from pathlib import Path
import shlex



import pandas as pd



from src.core.config import load_config

from src.dataset.inspector import inspect_csv, inspect_directory
from src.dataset.intelligence import DatasetIntelligencePipeline

from src.eda.pipeline import EDAPipeline

from src.cleaning.preprocessing import RegressionPreprocessor

from src.evaluation.model_selection import RegressionModelSelector

from src.evaluation.final_evaluation import RegressionFinalEvaluator

from src.router.factory import create_llm_client
from src.orchestrator.model_commands import (
    MODEL_HELP,
    ensure_task_model,
    handle_model_command,
    setup_model_switching,
)
from src.orchestrator.vision_commands import handle_vision_command, vision_auto_applies
from src.orchestrator.reason_commands import handle_reason_command
from src.orchestrator.file_routing import handle_auto_command, route_file_message

from src.router.conversation import ConversationManager

from src.agent.loop import AgentLoop

from src.agent.tools import create_default_tool_registry as _base_create_default_tool_registry


def create_default_tool_registry(*args, **kwargs):
    """Default agent registry plus the read-only CSV data tools (src/agent/data_tools.py)."""
    registry = _base_create_default_tool_registry(*args, **kwargs)
    if hasattr(registry, "allowed_roots") and hasattr(registry, "names"):
        try:
            from src.agent.data_tools import register_data_tools

            register_data_tools(registry)
        except Exception as error:  # never stop the assistant from starting
            print(f"[agent] Tool data CSV tidak dimuat: {error}")
    return registry


from src.competition.workflow import DACCompetitionWorkflow

from src.technical_evaluation.workflow import TechnicalEvaluationWorkflow





class CompetitionAssistant:

    def __init__(self):

        self.config = load_config()
        # Per-task model profiles (config/models.json); None when the file is absent.
        self.config, self.model_switcher = setup_model_switching(self.config)

        llm = self.config["llm"]



        # Main conversational model (Qwen).

        self.client = create_llm_client(llm)

        self.conversation = ConversationManager(self.client)



        # Agent model is configured independently (Gemma).

        agent_config = self.config.get("agent", {})



        if not isinstance(agent_config, dict):

            raise TypeError("Agent configuration must be an object.")



        enabled = agent_config.get("enabled", False)



        if not isinstance(enabled, bool):

            raise TypeError("agent.enabled must be a boolean.")



        self.agent_enabled = enabled

        self.agent = None

        self.agent_client = None

        self.agent_registry = None



        if self.agent_enabled:

            agent_provider = agent_config.get("provider", "lm_studio")



            if agent_provider != "lm_studio":

                raise ValueError(

                    "Agent Loop currently requires the LM Studio provider."

                )



            agent_model = agent_config.get("model")



            if not isinstance(agent_model, str) or not agent_model.strip():

                raise ValueError(

                    "agent.model must be a non-empty string."

                )



            agent_llm_config = {

                "provider": agent_provider,

                "base_url": agent_config.get(

                    "base_url",

                    llm["base_url"],

                ),

                "model": agent_model.strip(),

                "timeout_seconds": agent_config.get(

                    "timeout_seconds",

                    llm.get("timeout_seconds", 120),

                ),

            }



            self.agent_client = create_llm_client(agent_llm_config)



            if not callable(

                getattr(self.agent_client, "chat_completion", None)

            ):

                raise TypeError(

                    "Agent provider must support structured chat completion."

                )



            self.agent_registry = create_default_tool_registry(
                include_multimodal=True,
                include_model_discovery=True,
                include_model_recommendation=True,
                include_model_installation=True,
                include_shared_training=True,
                include_prediction_submission=True,
                include_experiments=True,
                include_knowledge=True,
                include_crosstest=True,
                include_ui=True,
                include_task=True,
            )



            self.agent = AgentLoop(

                client=self.agent_client,

                registry=self.agent_registry,

                max_steps=agent_config.get("max_steps", 6),

                max_tool_calls=agent_config.get("max_tool_calls", 8),

                max_turns=agent_config.get("max_turns", 10),

                max_tool_result_chars=agent_config.get(

                    "max_tool_result_chars",

                    12000,

                ),

            )



    def status(self):

        print("\n=== AI COMPETITION ASSISTANT ===")

        print(f"Environment : {self.config['environment']}")



        provider = self.config["llm"]["provider"].strip().lower()

        provider_labels = {

            "lm_studio": "LM Studio",

            "ollama": "Ollama",

        }

        provider_label = provider_labels.get(provider, provider)



        print(f"Provider    : {provider_label}")

        print(f"Model       : {self.config['llm']['model']}")

        print("Cloud       : Disabled")



        if getattr(self, "agent_enabled", False):

            agent_config = self.config["agent"]

            print("Agent       : Enabled")

            print(f"Agent Model : {agent_config['model']}")

        else:

            print("Agent       : Disabled")



        try:

            models = self.client.list_models()

            print(f"{provider_label} : Connected")

            print("Available models:")



            for model in models:

                print(f"  - {model}")



        except Exception as error:

            print(f"{provider_label} : Not available ({error})")



    def inspect(self, target):

        path = Path(target).expanduser()



        if path.is_file():

            result = inspect_csv(path)

        elif path.is_dir():

            result = inspect_directory(path)

        else:

            raise FileNotFoundError(f"Path not found: {path}")



        print("\n=== DATASET INSPECTION ===")



        for key, value in result.items():

            print(f"{key}: {value}")



    def run_eda(self, file_path, target=None):

        path = Path(file_path).expanduser()



        if not path.is_file():

            raise FileNotFoundError(f"File not found: {path}")



        if path.suffix.lower() != ".csv":

            raise ValueError("EDA saat ini hanya mendukung file CSV.")



        print("\nMembaca dataset...")



        dataframe = pd.read_csv(

            path,

            encoding="utf-8-sig"

        )



        if target is not None and target not in dataframe.columns:

            raise ValueError(

                f"Target '{target}' tidak ditemukan. "

                f"Kolom tersedia: {list(dataframe.columns)}"

            )



        print("Menjalankan EDA...")



        pipeline = EDAPipeline(

            dataframe=dataframe,

            target=target,

            output_dir="reports/eda",

            prefix=path.stem

        )



        results = pipeline.run()



        print("\n=== EDA COMPLETED ===")

        print(f"Dataset       : {path.name}")

        print(f"Rows          : {results['dataset']['rows']}")

        print(f"Columns       : {results['dataset']['columns']}")

        print(f"Target        : {target or 'Not specified'}")

        print(

            "Visualizations: "

            f"{results['visualizations']['total_files']}"

        )

        print(f"Report        : {results['report_path']}")



    def run_dataset_intelligence(
        self,
        file_path,
        target=None,
        task_type=None,
    ):
        path = Path(file_path).expanduser()

        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        if path.suffix.lower() != ".csv":
            raise ValueError(
                "Dataset Intelligence saat ini hanya mendukung CSV."
            )

        print("\nMembaca dataset untuk Dataset Intelligence...")

        dataframe = pd.read_csv(
            path,
            encoding="utf-8-sig",
        )

        if target is not None and target not in dataframe.columns:
            raise ValueError(
                f"Target '{target}' tidak ditemukan. "
                f"Kolom tersedia: {list(dataframe.columns)}"
            )

        print("Menjalankan Dataset Intelligence Pipeline...")

        pipeline = DatasetIntelligencePipeline(
            dataframe=dataframe,
            target=target,
            task_type=task_type,
            output_dir=Path("reports/dataset_intelligence"),
            prefix=path.stem,
        )

        results = pipeline.run()
        readiness = results.get("readiness", {})
        status = readiness.get("status", "UNKNOWN")

        print("\n=== DATASET INTELLIGENCE COMPLETED ===")
        print(f"Dataset       : {path.name}")
        print(f"Rows          : {results['dataset']['rows']}")
        print(f"Columns       : {results['dataset']['columns']}")
        print(f"Target        : {target or 'Not specified'}")
        print(f"Task type     : {task_type or 'Automatic detection'}")
        print(f"Readiness     : {status}")

        if status == "BLOCKED":
            print("\nTraining belum diizinkan. Temuan:")
            for issue in readiness.get("issues", []):
                print(
                    f"- {issue.get('check', 'unknown')}: "
                    f"{issue.get('message', issue.get('details', 'BLOCKED'))}"
                )

        print(f"Report        : {results.get('report_path', 'Not saved')}")
        return results


    def run_task(self, raw_arguments):
        """Phase 19: multi-table task intelligence. Code maps the tables; the main model (Qwen) only reads the competition text."""
        if not raw_arguments:
            print(
                "Gunakan: /task understand --data FOLDER --context FILE --out FOLDER  "
                "(juga: map, context, build, show, train, predict, notebook, check-llm). Model hanya membaca teks lomba, "
                "tidak melihat isi data dan tidak membuat prediksi"
            )
            return None
        from src.task_intelligence.cli import main as task_main

        try:
            tokens = shlex.split(raw_arguments, posix=False)
            tokens = [token.strip('"').strip("'") for token in tokens]
            code = task_main(tokens, client=getattr(self, "client", None))
        except SystemExit as exit_error:
            code = exit_error.code
        except Exception as error:
            print(f"\nTask error: {error}")
            return None
        if code not in (0, None):
            print(f"\nTask berhenti (kode {code}).")
        return code

    def run_ui(self, raw_arguments):
        """Phase 18.6: Stage 18 user interface (local 127.0.0.1; serve is read-only unless --allow-run, which starts only the Stage 17 commands in new folders)."""
        if not raw_arguments:
            print(
                "Gunakan: /ui status  (juga: selftest, overview, datasets, dataset, competitions, families, installed, "
                "check-model, hardware, runs, run-status, experiments, knowledge, crosstest, serve). "
                "serve membuka http://127.0.0.1:8765/ dan berhenti dengan Ctrl+C; tanpa --allow-run hanya membaca"
            )
            return None
        from src.ui.cli import main as ui_main

        try:
            tokens = shlex.split(raw_arguments, posix=False)
            tokens = [token.strip('"').strip("'") for token in tokens]
            code = ui_main(tokens)
        except SystemExit as exit_error:
            code = exit_error.code
        except Exception as error:
            print(f"\nUI error: {error}")
            return None
        if code not in (0, None):
            print(f"\nUI berhenti (kode {code}).")
        return code

    def run_crosstest(self, raw_arguments):
        """Phase 17.6: Stage 17 cross-dataset and cross-modality testing (local files only; test answers are read by the score step only)."""
        if not raw_arguments:
            print(
                "Gunakan: /crosstest status [--fixtures FOLDER] [--run FOLDER]  "
                "(juga: list, show, coverage, make, check, run, results, guard, matrix, compare, report, sweep). "
                "Jawaban tes hanya dibaca langkah skor; tidak ada jaringan"
            )
            return None
        from src.cross_testing.cli import main as crosstest_main

        try:
            tokens = shlex.split(raw_arguments, posix=False)
            tokens = [token.strip('"').strip("'") for token in tokens]
            code = crosstest_main(tokens)
        except SystemExit as exit_error:
            code = exit_error.code
        except Exception as error:
            print(f"\nCrosstest error: {error}")
            return None
        if code not in (0, None):
            print(f"\nCrosstest berhenti (kode {code}).")
        return code

    def run_knowledge(self, raw_arguments):
        """Phase 16.6: Stage 16 knowledge management (local files only; your notes are kept; Graphify is never run)."""
        if not raw_arguments:
            print(
                "Gunakan: /knowledge status --graph FOLDER [--vault FOLDER]  "
                "(juga: build, check, show, vault, vault-verify, notes, sync, guard, find, lineage, path, report, "
                "graphify-prepare). Teks '## My notes' Anda tidak pernah ditimpa; Graphify tidak pernah dijalankan; "
                "tidak ada jaringan"
            )
            return None
        from src.knowledge_management.cli import main as knowledge_main

        try:
            tokens = shlex.split(raw_arguments, posix=False)
            tokens = [token.strip('"').strip("'") for token in tokens]
            code = knowledge_main(tokens)
        except SystemExit as exit_error:
            code = exit_error.code
        except Exception as error:
            print(f"\nKnowledge error: {error}")
            return None
        if code not in (0, None):
            print(f"\nKnowledge berhenti (kode {code}).")
        return code

    def run_experiments(self, raw_arguments):
        """Phase 15.6: Stage 15 experiment management (local files only; notebooks are written, never run)."""
        if not raw_arguments:
            print(
                "Gunakan: /experiments scan --registry FOLDER  "
                "(juga: env, register, sync, tag, note, list, show, verify, manifest, verify-manifest, "
                "reproduce-steps, notebook, notebook-check, lineage, query, stale, report). "
                "Notebook hanya ditulis, tidak pernah dijalankan; tidak ada jaringan"
            )
            return None
        from src.experiment_management.cli import main as experiments_main

        try:
            tokens = shlex.split(raw_arguments, posix=False)
            tokens = [token.strip('"').strip("'") for token in tokens]
            code = experiments_main(tokens)
        except SystemExit as exit_error:
            code = exit_error.code
        except Exception as error:
            print(f"\nExperiments error: {error}")
            return None
        if code not in (0, None):
            print(f"\nExperiments berhenti (kode {code}).")
        return code

    def run_prediction_submission(self, raw_arguments):
        """Phase 14.6: Stage 14 prediction and submission (local files only; a loader you name predicts, nothing is uploaded)."""
        if not raw_arguments:
            print(
                "Gunakan: /submission plan --prediction FOLDER  "
                "(juga: template, from-source, validate, init, check, run, resume, status, stop, determinism, "
                "map-propose, map-check, map-build, validate-submission, validate-file, blend-plan, blend-build, "
                "ledger-add, ledger-event, ledger-show, ledger-verify, report). "
                "Prediksi hanya lewat run --loader paket.modul:fungsi; tidak ada unggahan"
            )
            return None
        from src.prediction_submission.cli import main as prediction_submission_main

        try:
            tokens = shlex.split(raw_arguments, posix=False)
            tokens = [token.strip('"').strip("'") for token in tokens]
            code = prediction_submission_main(tokens)
        except SystemExit as exit_error:
            code = exit_error.code
        except Exception as error:
            print(f"\nPrediction submission error: {error}")
            return None
        if code not in (0, None):
            print(f"\nPrediction submission berhenti (kode {code}).")
        return code

    def run_shared_training(self, raw_arguments):
        """Phase 13.6: Stage 13 shared training (this command never trains by itself; a runner you name does)."""
        if not raw_arguments:
            print(
                "Gunakan: /shared-training plan --run FOLDER  "
                "(juga: template, validate, init, split, leakage, evaluate, run, resume, stop, status, "
                "repeat, compare, report). Pelatihan hanya lewat run --runner paket.modul:fungsi"
            )
            return None
        from src.shared_training.cli import main as shared_training_main

        try:
            tokens = shlex.split(raw_arguments, posix=False)
            tokens = [token.strip('"').strip("'") for token in tokens]
            code = shared_training_main(tokens)
        except SystemExit as exit_error:
            code = exit_error.code
        except Exception as error:
            print(f"\nShared training error: {error}")
            return None
        if code not in (0, None):
            print(f"\nShared training berhenti (kode {code}).")
        return code

    def run_model_installation(self, raw_arguments):
        """Phase 12.6: Stage 12 model installation (offline unless download --online --execute)."""
        if not raw_arguments:
            print(
                "Gunakan: /model-install preflight --decision FOLDER --models-dir FOLDER  "
                "(juga: report, download, register, list, check, verify, usage, remove, clean). "
                "Unduhan hanya dengan: download ... --online --execute"
            )
            return None
        from src.model_installation.cli import main as model_installation_main

        try:
            tokens = shlex.split(raw_arguments, posix=False)
            tokens = [token.strip('"').strip("'") for token in tokens]
            code = model_installation_main(tokens)
        except SystemExit as exit_error:
            code = exit_error.code
        except Exception as error:
            print(f"\nModel installation error: {error}")
            return None
        if code not in (0, None):
            print(f"\nModel installation berhenti (kode {code}).")
        return code

    def run_model_recommendation(self, raw_arguments):
        """Phase 11.6: Stage 11 model recommendation (offline; decide never downloads)."""
        if not raw_arguments:
            print(
                "Gunakan: /model-recommend report --modality MODALITY --task TASK "
                "[--policy POLICY.json] [--online] --output-dir FOLDER  "
                "(juga: recommend, decide, verify, evidence, families, baselines)"
            )
            return None
        from src.model_recommendation.cli import main as model_recommendation_main

        try:
            tokens = shlex.split(raw_arguments, posix=False)
            tokens = [token.strip('"').strip("'") for token in tokens]
            code = model_recommendation_main(tokens)
        except SystemExit as exit_error:
            code = exit_error.code
        except Exception as error:
            print(f"\nModel recommendation error: {error}")
            return None
        if code not in (0, None):
            print(f"\nModel recommendation berhenti (kode {code}).")
        return code

    def run_model_discovery(self, raw_arguments):
        """Phase 10.6: Stage 10 model discovery (metadata only; offline unless --online)."""
        if not raw_arguments:
            print(
                "Gunakan: /model-discovery report --modality MODALITY --task TASK "
                "[--num-samples N] [--policy POLICY.json] [--online] "
                "[--output-dir FOLDER]  (juga: discover, assess, policy, hardware)"
            )
            return None
        from src.model_discovery.__main__ import run as model_discovery_main

        try:
            tokens = shlex.split(raw_arguments, posix=False)
            tokens = [token.strip('"').strip("'") for token in tokens]
            code = model_discovery_main(tokens)
        except SystemExit as exit_error:
            code = exit_error.code
        except Exception as error:
            print(f"\nModel discovery error: {error}")
            return None
        if code not in (0, None):
            print(f"\nModel discovery berhenti (kode {code}).")
        return code

    def run_multimodal(self, raw_arguments):
        """Phase 9.6: Stage 9 multimodal pipeline (writes only to --output)."""
        if not raw_arguments:
            print(
                "Gunakan: /multimodal SOURCE --output FOLDER "
                "[--modality MODALITY=COL] [--id-column ID] "
                "[--label-column LABEL] [--split-column SPLIT] "
                "[--sample-submission CSV] [--neural auto|on|off]"
            )
            return None
        from src.multimodal.multimodal_pipeline import main as multimodal_main

        try:
            tokens = shlex.split(raw_arguments, posix=False)
            tokens = [token.strip('"').strip("'") for token in tokens]
            code = multimodal_main(tokens)
        except SystemExit as exit_error:
            code = exit_error.code
        except Exception as error:
            print(f"\nMultimodal pipeline error: {error}")
            return None
        if code not in (0, None):
            print(f"\nMultimodal pipeline berhenti (kode {code}).")
        return code

    def run_regression(self, file_path, target):

        path = Path(file_path).expanduser()



        if not path.is_file():

            raise FileNotFoundError(

                f"File not found: {path}"

            )



        if path.suffix.lower() != ".csv":

            raise ValueError(

                "Regression saat ini hanya mendukung file CSV."

            )



        if not target:

            raise ValueError(

                "Target wajib ditentukan dengan --target COLUMN."

            )



        print("\nMembaca dataset untuk regression...")



        dataframe = pd.read_csv(

            path,

            encoding="utf-8-sig"

        )



        if target not in dataframe.columns:

            raise ValueError(

                f"Target '{target}' tidak ditemukan. "

                f"Kolom tersedia: {list(dataframe.columns)}"

            )



        print("Menjalankan preprocessing...")



        preprocessor = RegressionPreprocessor()

        preprocessing_result = preprocessor.prepare(

            dataframe,

            target

        )



        print("Menjalankan Cross Validation dan Model Selection...")



        selection_result = RegressionModelSelector().select(

            preprocessing_result

        )



        print("Menjalankan Final Evaluation pada test set...")



        final_result = RegressionFinalEvaluator(

            preprocessor=RegressionPreprocessor()

        ).evaluate(

            selection_result,

            preprocessing_result

        )



        print("\n=== REGRESSION COMPLETED ===")

        print(f"Dataset              : {path.name}")

        print(f"Target               : {target}")

        print(f"Rows                 : {len(dataframe)}")

        print(

            "Dropped target rows  : "

            f"{preprocessing_result.dropped_target_rows}"

        )

        print(

            "Training samples     : "

            f"{final_result.training_samples}"

        )

        print(

            "Test samples         : "

            f"{final_result.test_samples}"

        )

        print(

            "Selected model       : "

            f"{final_result.selected_model_name}"

        )



        print("\n=== MODEL SELECTION TABLE ===")

        print(

            selection_result.selection_table.to_string(

                index=False

            )

        )



        print("\n=== FINAL TEST METRICS ===")



        for metric, value in final_result.metrics.items():

            if isinstance(value, float):

                print(f"{metric:20}: {value:.6f}")

            else:

                print(f"{metric:20}: {value}")



        print("\nPredictions generated: "

              f"{len(final_result.predictions)}")



        return final_result



    def run_competition(self, spec_path):

        path = Path(spec_path).expanduser()



        if not path.is_file():

            raise FileNotFoundError(

                f"Competition specification not found: {path}"

            )



        if path.suffix.lower() != ".json":

            raise ValueError(

                "Competition specification must be a JSON file."

            )



        print("\nStarting DAC competition workflow...")

        result = DACCompetitionWorkflow(path).run()

        final_result = result.final_evaluation_result



        print("\n=== DAC WORKFLOW COMPLETED ===")

        print(f"Competition      : {result.spec.name}")

        print(f"Selected model   : {final_result.selected_model_name}")

        print(f"Training samples : {final_result.training_samples}")

        print(f"Holdout samples  : {final_result.holdout_samples}")



        print("\n=== MODEL COMPARISON ===")

        print(result.comparison_result.comparison_table.to_string(

            index=False

        ))



        print("\n=== HOLDOUT METRICS ===")

        for metric, value in final_result.metrics.items():

            if isinstance(value, float):

                print(f"{metric:24}: {value:.6f}")

            else:

                print(f"{metric:24}: {value}")



        unresolved = [

            issue for issue in result.spec.issues

            if issue.resolution_required

        ]



        if unresolved:

            print("\n=== UNRESOLVED COMPETITION ISSUES ===")

            for issue in unresolved:

                print(f"- {issue.category}: {issue.message}")



        return result



    def run_technical_evaluation(self, spec_path):

        path = Path(spec_path).expanduser()



        if not path.is_file():

            raise FileNotFoundError(

                f"Competition specification not found: {path}"

            )



        if path.suffix.lower() != ".json":

            raise ValueError(

                "Competition specification must be a JSON file."

            )



        print("\nStarting technical evaluation...")

        result = TechnicalEvaluationWorkflow(path).run()

        evaluation = result.evaluation_result



        print("\n=== TECHNICAL EVALUATION COMPLETED ===")

        print(f"Competition : {result.spec.name}")

        print(f"Overall     : {evaluation.overall_status}")

        print(f"Report      : {result.report_path}")



        print("\n=== CHECK RESULTS ===")

        for name, check in evaluation.checks.items():

            print(f"{name:28}: {check.get('status', 'UNKNOWN')}")



        print("\nNo model was trained by this command.")

        return result



    def ask_multiline(self):

        print("\nMode input panjang aktif.")

        print("Tempel atau tulis prompt dalam beberapa baris.")

        print("Ketik /send pada baris tersendiri untuk mengirim.")

        print("Ketik /cancel untuk membatalkan.\n")



        lines = []



        while True:

            try:

                line = input("... ")



                if line.strip() == "/send":

                    break



                if line.strip() == "/cancel":

                    print("Prompt dibatalkan.")

                    return



                lines.append(line)



            except (KeyboardInterrupt, EOFError):

                print("\nInput dibatalkan.")

                return



        message = "\n".join(lines).strip()



        if not message:

            print("Prompt kosong. Tidak dikirim.")

            return



        print("\nMengirim seluruh prompt ke model lokal...")
        ensure_task_model(self, "code")



        try:

            response = self.conversation.send(message)

            print(f"\nAssistant > {response}")



        except Exception as error:

            print(f"\nLocal model error: {error}")



    def run_agent(self, message):

        if not getattr(self, "agent_enabled", False) or self.agent is None:

            raise RuntimeError("Agent is disabled in app.json.")
        ensure_task_model(self, "agent")



        response = self.agent.run(message)



        print(f"\nAgent > {response}")



        trace = self.agent.last_trace



        if trace:

            print("\n=== AGENT TOOL TRACE ===")



            for item in trace:

                print(

                    f"Tool: {item.get('tool')} | "

                    f"Status: {item.get('status')} | "

                    f"Step: {item.get('step')}"

                )



        return response



    def ask_agent_multiline(self):

        print("\nAgent mode aktif.")

        print("Tulis prompt dalam beberapa baris.")

        print("Ketik /send pada baris tersendiri untuk mengirim.")

        print("Ketik /cancel untuk membatalkan.\n")



        lines = []



        while True:

            try:

                line = input("agent ... ")



                if line.strip() == "/send":

                    break



                if line.strip() == "/cancel":

                    print("Agent prompt dibatalkan.")

                    return



                lines.append(line)



            except (KeyboardInterrupt, EOFError):

                print("\nAgent input dibatalkan.")

                return



        message = "\n".join(lines).strip()



        if not message:

            print("Agent prompt kosong. Tidak dikirim.")

            return



        try:

            self.run_agent(message)

        except Exception as error:

            print(f"\nAgent error: {error}")



    def show_agent_history(self):

        if not getattr(self, "agent_enabled", False) or self.agent is None:

            print("Agent tidak aktif.")

            return



        history = self.agent.history

        turns = sum(

            1 for item in history

            if item.get("role") == "user"

        )



        print(f"\n=== AGENT HISTORY ({turns} turns) ===")



        if not history:

            print("Belum ada percakapan agent.")

            return



        for message in history:

            role = message.get("role", "unknown").upper()

            content = message.get("content")



            print(f"\n{role}:")



            if content:

                print(content)



            for tool_call in message.get("tool_calls", []):

                function = tool_call.get("function", {})

                print(

                    f"Tool call: {function.get('name')} "

                    f"Arguments: {function.get('arguments')}"

                )



            if message.get("role") == "tool":

                print(f"Tool call ID: {message.get('tool_call_id')}")



    def reset_agent(self):

        if not getattr(self, "agent_enabled", False) or self.agent is None:

            print("Agent tidak aktif.")

            return



        self.agent.reset()

        print("Riwayat agent berhasil dihapus.")



    def run(self):

        print("\nAI Competition Assistant")

        print("Ketik /help untuk melihat perintah.")

        print("Ketik /quit untuk keluar.")



        while True:

            try:

                command = input("\nYou > ").strip()



                if not command:

                    continue



                if command == "/vault" or command.startswith("/vault "):
                    from src.integrations.auto_vault import handle_command  # Phase 20.1
                    handle_command(command[len("/vault"):].strip())
                    continue

                if command == "/quit":

                    from src.integrations.auto_vault import on_quit  # Phase 20.1
                    on_quit()
                    print("Assistant stopped.")

                    break



                if command == "/help":

                    print("""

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

  /eda PATH --target COLUMN   Menjalankan EDA dengan target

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
                              Multi-tabel: peta tabel dan relasi (kode), pemahaman task dari teks lomba (model utama/Qwen, JSON tervalidasi)
  /technical-evaluation PATH_TO_SPEC.json

                              Menjalankan evaluasi teknis kompetisi

  /ask                        Chat dengan model utama (Qwen)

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

  /eda dataset.csv --target income
     /dataset-intelligence dataset.csv
     /dataset-intelligence dataset.csv --target label --task-type classification

  /regression dataset.csv --target income

  /regression "D:\\data folder\\dataset.csv" --target income

""")

                    continue



                if command == "/auto" or command.startswith("/auto "):
                    handle_auto_command(self, command[len("/auto"):].strip())
                    continue
                if command == "/reason" or command.startswith("/reason "):
                    handle_reason_command(self, command[len("/reason"):].strip())
                    continue
                if command == "/vision" or command.startswith("/vision "):
                    handle_vision_command(self, command[len("/vision"):].strip())
                    continue
                if command == "/model" or command.startswith("/model "):
                    handle_model_command(self, command[len("/model"):].strip())
                    continue
                if command == "/status":

                    self.status()

                    continue



                if command == "/history":

                    history = self.conversation.history

                    turns = len(history) // 2



                    print(f"\n=== CONVERSATION HISTORY ({turns} turns) ===")

                    if not history:

                        print("Belum ada percakapan.")

                    else:

                        for message in history:

                            role = message["role"].upper()

                            print(f"\n{role}:")

                            print(message["content"])



                    continue



                if command == "/reset":

                    self.conversation.reset()

                    print("Riwayat percakapan sesi ini telah dihapus.")

                    continue



                if command == "/ask":

                    self.ask_multiline()

                    continue



                if command == "/agent-history":

                    self.show_agent_history()

                    continue



                if command == "/agent-reset":

                    self.reset_agent()

                    continue



                if command == "/agent":

                    self.ask_agent_multiline()

                    continue



                if command.startswith("/agent "):

                    message = command[len("/agent "):].strip()



                    if not message:

                        print("Gunakan: /agent PROMPT")

                    else:

                        try:

                            self.run_agent(message)

                        except Exception as error:

                            print(f"\\nAgent error: {error}")



                    continue



                if command.startswith("/inspect "):

                    target = command[len("/inspect "):].strip().strip('"')



                    try:

                        self.inspect(target)

                    except Exception as error:

                        print(f"\nInspection error: {error}")



                    continue



                if command == "/technical-evaluation":

                    print(

                        "Gunakan: /technical-evaluation PATH_TO_SPEC.json"

                    )

                    continue



                if command.startswith("/technical-evaluation "):

                    try:

                        spec_path = command[

                            len("/technical-evaluation "):

                        ].strip().strip('"')



                        if not spec_path:

                            raise ValueError(

                                "Path spesifikasi kompetisi tidak boleh kosong."

                            )



                        self.run_technical_evaluation(spec_path)

                    except Exception as error:

                        print(f"\nTechnical evaluation error: {error}")

                    continue



                if command == "/competition":

                    print("Gunakan: /competition PATH_TO_SPEC.json")

                    continue



                if command.startswith("/competition "):

                    try:

                        spec_path = command[len("/competition "):].strip().strip('"')

                        if not spec_path:

                            raise ValueError("Path spesifikasi kompetisi tidak boleh kosong.")

                        self.run_competition(spec_path)

                    except Exception as error:

                        print(f"\nCompetition error: {error}")

                    continue



                if command == "/regression":

                    print(

                        "Gunakan: /regression PATH --target COLUMN"

                    )

                    continue



                if command.startswith("/regression "):

                    try:

                        arguments = command[len("/regression "):].strip()



                        if " --target " not in arguments:

                            raise ValueError(

                                "Gunakan format: "

                                "/regression PATH --target COLUMN"

                            )



                        file_argument, target_argument = arguments.rsplit(

                            " --target ", 1

                        )



                        file_path = file_argument.strip().strip('"')

                        target_column = target_argument.strip().strip('"')



                        if not file_path:

                            raise ValueError(

                                "Path file tidak boleh kosong."

                            )



                        if not target_column:

                            raise ValueError(

                                "Nama target tidak boleh kosong."

                            )



                        self.run_regression(

                            file_path,

                            target_column

                        )



                    except Exception as error:

                        print(f"\\nRegression error: {error}")



                    continue



                if command == "/task" or command.startswith(
                    "/task "
                ):
                    self.run_task(
                        command[len("/task"):].strip()
                    )
                    continue

                if command == "/ui" or command.startswith(
                    "/ui "
                ):
                    self.run_ui(
                        command[len("/ui"):].strip()
                    )
                    continue

                if command == "/crosstest" or command.startswith(
                    "/crosstest "
                ):
                    self.run_crosstest(
                        command[len("/crosstest"):].strip()
                    )
                    continue

                if command == "/knowledge" or command.startswith(
                    "/knowledge "
                ):
                    self.run_knowledge(
                        command[len("/knowledge"):].strip()
                    )
                    continue

                if command == "/experiments" or command.startswith(
                    "/experiments "
                ):
                    self.run_experiments(
                        command[len("/experiments"):].strip()
                    )
                    continue

                if command == "/submission" or command.startswith(
                    "/submission "
                ):
                    self.run_prediction_submission(
                        command[len("/submission"):].strip()
                    )
                    continue

                if command == "/shared-training" or command.startswith(
                    "/shared-training "
                ):
                    self.run_shared_training(
                        command[len("/shared-training"):].strip()
                    )
                    continue

                if command == "/model-install" or command.startswith(
                    "/model-install "
                ):
                    self.run_model_installation(
                        command[len("/model-install"):].strip()
                    )
                    continue

                if command == "/model-recommend" or command.startswith(
                    "/model-recommend "
                ):
                    self.run_model_recommendation(
                        command[len("/model-recommend"):].strip()
                    )
                    continue

                if command == "/model-discovery" or command.startswith(
                    "/model-discovery "
                ):
                    self.run_model_discovery(
                        command[len("/model-discovery"):].strip()
                    )
                    continue

                if command == "/multimodal" or command.startswith(
                    "/multimodal "
                ):
                    self.run_multimodal(command[len("/multimodal"):].strip())
                    continue

                if command == "/dataset-intelligence":
                    print(
                        "Gunakan: /dataset-intelligence PATH "
                        "[--target COLUMN] "
                        "[--task-type classification|regression]"
                    )
                    continue

                if command.startswith("/dataset-intelligence "):
                    try:
                        raw_arguments = command[
                            len("/dataset-intelligence "):
                        ].strip()

                        tokens = shlex.split(
                            raw_arguments,
                            posix=False,
                        )
                        tokens = [
                            token.strip('"').strip("'")
                            for token in tokens
                        ]

                        if not tokens or not tokens[0]:
                            raise ValueError("Path dataset wajib diberikan.")

                        file_path = tokens[0]
                        options = {
                            "--target": None,
                            "--task-type": None,
                        }

                        index = 1
                        while index < len(tokens):
                            option = tokens[index]

                            if option not in options:
                                raise ValueError(
                                    f"Argumen tidak dikenal: {option}"
                                )

                            if options[option] is not None:
                                raise ValueError(
                                    f"Argumen duplikat: {option}"
                                )

                            if (
                                index + 1 >= len(tokens)
                                or tokens[index + 1].startswith("--")
                            ):
                                raise ValueError(
                                    f"Nilai untuk {option} wajib diberikan."
                                )

                            options[option] = tokens[index + 1]
                            index += 2

                        target_column = options["--target"]
                        task_type = options["--task-type"]

                        if task_type is not None:
                            task_type = task_type.lower()

                            if task_type not in {
                                "classification",
                                "regression",
                            }:
                                raise ValueError(
                                    "task-type harus classification "
                                    "atau regression."
                                )

                        self.run_dataset_intelligence(
                            file_path,
                            target=target_column,
                            task_type=task_type,
                        )

                    except Exception as error:
                        print(f"\nDataset Intelligence error: {error}")

                    continue

                if command.startswith("/eda "):

                    try:

                        arguments = command[len("/eda "):].strip()

                        target_column = None



                        if " --target " in arguments:

                            file_argument, target_argument = arguments.rsplit(

                                " --target ", 1

                            )



                            file_path = file_argument.strip().strip('"')

                            target_column = target_argument.strip().strip('"')

                        else:

                            file_path = arguments.strip().strip('"')



                        if not file_path:

                            raise ValueError("Path file tidak boleh kosong.")



                        if " --target " in arguments and not target_column:

                            raise ValueError(

                                "Nama kolom target tidak boleh kosong."

                            )



                        self.run_eda(

                            file_path,

                            target=target_column

                        )



                    except Exception as error:

                        print(f"\nEDA error: {error}")



                    continue



                try:

                    if vision_auto_applies(self, command):
                        handle_vision_command(self, command)
                        continue
                    if route_file_message(self, command):
                        continue
                    ensure_task_model(self, "code")
                    response = self.conversation.send(command)

                    print(f"\nAssistant > {response}")



                except Exception as error:

                    print(f"\nLocal model error: {error}")



            except (KeyboardInterrupt, EOFError):

                print("\nAssistant stopped.")

                break



            except Exception as error:

                print(f"\nError: {error}")
