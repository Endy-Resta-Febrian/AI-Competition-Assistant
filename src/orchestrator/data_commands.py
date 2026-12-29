"""Commands that read a CSV file, a folder or a competition specification."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.cleaning.preprocessing import RegressionPreprocessor
from src.competition.loader import load_competition_spec
from src.competition.universal_workflow import UniversalCompetitionWorkflow
from src.competition.workflow import AuditPriorityWorkflow
from src.competition.workflow_contracts import WorkflowStatus
from src.dataset.automatic_features import choose_features
from src.dataset.csv_reader import read_dataset_csv, report_prefix
from src.dataset.inspector import inspect_csv, inspect_directory
from src.dataset.intelligence import DatasetIntelligencePipeline
from src.dataset.readiness_integration import readiness_warnings
from src.eda.pipeline import EDAPipeline
from src.evaluation.final_evaluation import RegressionFinalEvaluator
from src.evaluation.model_selection import RegressionModelSelector
from src.technical_evaluation.workflow import TechnicalEvaluationWorkflow


def _read_for_analysis(path, target, task_type):
    """The CSV, with a line on the screen for anything read differently."""
    dataframe, delimiter, codes = read_dataset_csv(
        path, numeric_columns=[target] if task_type == "regression" else []
    )
    if delimiter != ",":
        print(f"Pemisah kolom : {delimiter!r}")
    if codes:
        print(f"Dibaca sebagai kode (berawalan nol): {', '.join(codes)}")
    return dataframe


def _is_audit_priority(spec):
    """The audit priority flow has its own fixed rules; every other metric is general."""
    metric = "".join(
        letter for letter in str(spec.evaluation_metric or "").lower()
        if letter.isalnum()
    )
    return spec.task_type == "classification" and (
        not metric or metric.startswith("normalizedrecall")
    )


def _print_duplicates(duplicates):
    exact = duplicates["exact"]
    print(f"Duplikat      : {exact['count']} baris ({exact['percentage']}%)")
    content = duplicates["ignoring_identifiers"]
    if content is not None:
        print(
            f"                {content['count']} baris ({content['percentage']}%)"
            f" tanpa kolom ID ({', '.join(duplicates['identifier_columns'])})"
        )


def _print_class_relationships(relationships, target, limit=5):
    strongest = [
        (name, item["strength"])
        for name, item in (relationships or {}).items() if item["strength"]
    ][:limit]
    if strongest:
        print(f"\nFitur yang paling membedakan '{target}' (0 sampai 1):")
        for name, strength in strongest:
            print(f"  {name}: {strength:.2f}")


def _print_feature_insights(insights, target, show_strength, limit=5):
    """What the feature analyses found; nothing found prints nothing."""
    related = [item for item in insights["relationships"] if item["significant"]][:limit] if show_strength else []
    if related:
        print(f"\nFitur yang paling berhubungan dengan '{target}' (0 sampai 1):")
        for item in related:
            print(f"  {item['feature']}: {item['strength']:.2f}")
    if insights["repeated_information"]:
        print("\nFitur yang isinya hampir sama (cukup simpan salah satu untuk model linear):")
        for item in insights["repeated_information"][:limit]:
            print(f"  {' dan '.join(map(str, item['features']))}: {item['strength'] or 0:.2f}")
    if insights["interactions"]:
        print("\nPasangan yang bersama-sama memberi informasi tambahan (coba jadikan fitur baru):")
        for item in insights["interactions"][:limit]:
            print(f"  {' x '.join(map(str, item['features']))}: {item['effect_size']:.2f}")
    for note in insights["notes"]:
        print(f"Catatan fitur : {note}")


class DataCommandsMixin:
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

    def run_eda(self, file_path, target=None, task_type=None):
        path = Path(file_path).expanduser()

        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        if path.suffix.lower() != ".csv":
            raise ValueError("EDA saat ini hanya mendukung file CSV.")

        print("\nMembaca dataset...")

        dataframe = _read_for_analysis(path, target, task_type)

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
            prefix=report_prefix(path),
            task_type=task_type,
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

        _print_duplicates(results["duplicates"])
        _print_class_relationships(results["class_relationships"], target)
        _print_feature_insights(
            results["feature_insights"], target,
            show_strength=results["class_relationships"] is None,
        )

        analysis = results["target_analysis"]
        if analysis is not None and not analysis["available"]:
            print(f"\nPERINGATAN: target '{target}' belum dianalisis.")
            if analysis["task_type"] is None:
                print(
                    "Jenis task tidak dapat ditentukan otomatis. "
                    "Jalankan ulang dengan salah satu:"
                )
                for option in ("classification", "regression"):
                    print(
                        f'  /eda "{file_path}" --target {target} '
                        f"--task-type {option}"
                    )
            else:
                print(analysis["details"]["warning"])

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

        dataframe = _read_for_analysis(path, target, task_type)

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
            prefix=report_prefix(path),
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

        dataframe = _read_for_analysis(path, target, "regression")

        if target not in dataframe.columns:
            raise ValueError(
                f"Target '{target}' tidak ditemukan. "
                f"Kolom tersedia: {list(dataframe.columns)}"
            )

        # Judged on the rows that are trained on: those with a number as target.
        answers = pd.to_numeric(dataframe[target], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        roles, left_out = choose_features(
            dataframe.assign(**{target: answers})[answers.notna()],
            target,
            "regression",
        )

        for column, reason in left_out.items():
            print(f"Tidak dipakai : {column} ({reason})")

        print("Menjalankan preprocessing...")

        preprocessor = RegressionPreprocessor()
        preprocessing_result = preprocessor.prepare(
            dataframe.drop(columns=list(left_out)),
            target,
            feature_roles=roles,
        )

        for warning in readiness_warnings(
            getattr(preprocessing_result, "readiness_certificate", None)
        ):
            print(f"Peringatan    : {warning}")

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

        if not _is_audit_priority(load_competition_spec(path)):
            return self._run_general_competition(path)

        print("\nStarting audit priority workflow...")
        result = AuditPriorityWorkflow(path).run()
        final_result = result.final_evaluation_result

        print("\n=== AUDIT PRIORITY WORKFLOW COMPLETED ===")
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

    @staticmethod
    def _run_general_competition(path):
        print("\nStarting competition workflow...")
        result = UniversalCompetitionWorkflow(path).run()

        for warning in result.warnings:
            print(f"Peringatan    : {warning}")

        if result.status != WorkflowStatus.COMPLETED:
            raise ValueError("; ".join(result.errors))

        final_result = result.final_evaluation_result
        print("\n=== COMPETITION WORKFLOW COMPLETED ===")
        print(f"Competition      : {result.competition_name}")
        print(f"Selected model   : {final_result.selected_model_name}")
        print(f"Selection metric : {result.selection_result.selection_metric}")

        print("\n=== MODEL COMPARISON ===")
        print(result.selection_result.ranking_table.to_string(index=False))

        print("\n=== HOLDOUT METRICS ===")
        for metric, value in final_result.metrics.items():
            shown = f"{value:.6f}" if isinstance(value, float) else value
            print(f"{metric:24}: {shown}")

        print(f"\nSubmission       : {result.submission_path}")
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
