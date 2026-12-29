from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from src.dataset.ml_readiness import MLReadinessEngine
from src.dataset.leakage import find_target_copies
from src.dataset.quality import DataQualityChecker
from src.dataset.schema_profiler import UniversalSchemaProfiler


@dataclass
class UniversalDatasetReadinessResult:
    status: str
    ready: bool
    target_column: str | None
    task_type: str | None
    task_variant: str | None
    feature_columns: list
    feature_roles: dict
    checks: dict
    issues: list
    schema_profile: dict | None

    def to_dict(self):
        return asdict(self)


class UniversalDatasetReadinessGate:
    """
    Read-only readiness gate shared by regression and classification.

    Training is allowed only when all applicable checks pass.
    Outliers, duplicate rows and suspicious column names are warnings:
    ordinary data has them. A column whose values repeat the target blocks
    training until a rationale is recorded in reviewed_findings.
    """

    SUPPORTED_FEATURE_ROLES = {
        "numerical",
        "categorical",
        "ordinal",
    }

    SUPPORTED_PHYSICAL_TYPES = {
        "numeric",
        "string",
        "boolean",
        "categorical",
    }

    REVIEWABLE_FINDINGS = {
        "duplicate_rows",
        "outliers",
        "potential_leakage",
    }

    def evaluate(
        self,
        dataframe,
        target_column,
        task_type=None,
        feature_columns=None,
        id_column=None,
        excluded_columns=None,
        declared_roles=None,
        test_dataframe=None,
        missing_value_strategy="median_constant",
        minimum_class_samples=3,
        class_imbalance_strategy=None,
        reviewed_findings=None,
    ):
        checks = {}
        issues = []
        schema_profile = None
        roles = {
            "numerical": [],
            "categorical": [],
            "ordinal": [],
        }

        feature_columns = (
            list(feature_columns)
            if feature_columns is not None
            else []
        )
        excluded_columns = list(excluded_columns or [])
        declared_roles = dict(declared_roles or {})
        reviewed_findings = dict(reviewed_findings or {})

        detected_task = None
        task_variant = None

        def record(name, status, details):
            checks[name] = {
                "status": status,
                "details": details,
            }
            if status == "BLOCKED":
                issues.append({
                    "check": name,
                    "level": "BLOCKED",
                    "message": details,
                })

        def reviewed_reason(name):
            value = reviewed_findings.get(name)
            if isinstance(value, str) and value.strip():
                return value.strip()
            return None

        def result():
            status = (
                "BLOCKED"
                if any(
                    item["status"] == "BLOCKED"
                    for item in checks.values()
                )
                else "READY"
            )
            return UniversalDatasetReadinessResult(
                status=status,
                ready=status == "READY",
                target_column=target_column,
                task_type=detected_task,
                task_variant=task_variant,
                feature_columns=feature_columns,
                feature_roles=roles,
                checks=checks,
                issues=issues,
                schema_profile=schema_profile,
            )

        # 1. Input and dataset structure.
        if not isinstance(dataframe, pd.DataFrame):
            record(
                "dataset_structure",
                "BLOCKED",
                "Input harus berupa pandas DataFrame.",
            )
            return result()

        if dataframe.empty:
            record(
                "dataset_structure",
                "BLOCKED",
                "Dataset kosong.",
            )
            return result()

        if dataframe.columns.duplicated().any():
            duplicate_columns = (
                dataframe.columns[
                    dataframe.columns.duplicated()
                ].tolist()
            )
            record(
                "dataset_structure",
                "BLOCKED",
                f"Nama kolom duplikat: {duplicate_columns}",
            )
            return result()

        record(
            "dataset_structure",
            "PASS",
            {
                "rows": int(len(dataframe)),
                "columns": int(len(dataframe.columns)),
            },
        )

        # 2. Target and task detection.
        if (
            not isinstance(target_column, str)
            or not target_column.strip()
            or target_column not in dataframe.columns
        ):
            record(
                "target_task",
                "BLOCKED",
                "Target wajib ditentukan dan harus tersedia di dataset.",
            )
            return result()

        if task_type not in {None, "regression", "classification"}:
            record(
                "target_task",
                "BLOCKED",
                "task_type harus regression, classification, atau None.",
            )
            return result()

        target = dataframe[target_column]

        if target.isna().any():
            record(
                "target_task",
                "BLOCKED",
                "Target mengandung missing values.",
            )
            return result()

        if target.nunique(dropna=True) < 2:
            record(
                "target_task",
                "BLOCKED",
                "Target harus mempunyai minimal dua nilai unik.",
            )
            return result()

        try:
            readiness_engine = MLReadinessEngine(dataframe)
            detection = readiness_engine.determine_task_type(
                target_column,
                task_type=task_type,
            )
            detected_task = detection["task_type"]
            task_variant = detection.get("task_variant")
        except (TypeError, ValueError) as exc:
            record("target_task", "BLOCKED", str(exc))
            return result()

        if detected_task is None:
            record(
                "target_task",
                "BLOCKED",
                "Jenis task belum dapat ditentukan. "
                "Tentukan task_type secara eksplisit.",
            )
            return result()

        if detected_task == "regression":
            if not pd.api.types.is_numeric_dtype(target.dtype):
                record(
                    "target_task",
                    "BLOCKED",
                    "Target regression harus bertipe numerik.",
                )
                return result()

            if not pd.to_numeric(
                target, errors="coerce"
            ).map(lambda value: pd.notna(value) and abs(value) != float("inf")).all():
                record(
                    "target_task",
                    "BLOCKED",
                    "Target regression mengandung nilai non-finite.",
                )
                return result()

        record(
            "target_task",
            "PASS",
            {
                "target": target_column,
                "task_type": detected_task,
                "task_variant": task_variant,
                "task_detection_status": detection["status"],
                "task_confidence": detection["confidence"],
                "unique_values": int(target.nunique()),
            },
        )

        # 3. Feature list and declarations.
        if not isinstance(excluded_columns, list):
            record(
                "feature_selection",
                "BLOCKED",
                "excluded_columns harus berupa list.",
            )
            return result()

        if feature_columns is None or not feature_columns:
            feature_columns = [
                column
                for column in dataframe.columns
                if column != target_column
                and column != id_column
                and column not in excluded_columns
            ]

        if (
            not isinstance(feature_columns, list)
            or not feature_columns
            or any(
                not isinstance(column, str) or not column.strip()
                for column in feature_columns
            )
            or len(feature_columns) != len(set(feature_columns))
        ):
            record(
                "feature_selection",
                "BLOCKED",
                "feature_columns harus berisi nama fitur unik dan tidak kosong.",
            )
            return result()

        missing_features = sorted(
            set(feature_columns) - set(dataframe.columns)
        )
        forbidden = {
            column
            for column in (target_column, id_column)
            if column is not None
        }
        forbidden.update(excluded_columns)
        forbidden_features = sorted(
            set(feature_columns) & forbidden
        )

        if missing_features or forbidden_features:
            record(
                "feature_selection",
                "BLOCKED",
                {
                    "missing_features": missing_features,
                    "forbidden_features": forbidden_features,
                },
            )
            return result()

        if not isinstance(declared_roles, dict):
            record(
                "feature_selection",
                "BLOCKED",
                "declared_roles harus berupa dictionary column-to-role.",
            )
            return result()

        invalid_declarations = {
            column: role
            for column, role in declared_roles.items()
            if column not in dataframe.columns
            or role not in self.SUPPORTED_FEATURE_ROLES
        }

        if invalid_declarations:
            record(
                "feature_selection",
                "BLOCKED",
                f"Deklarasi peran tidak valid: {invalid_declarations}",
            )
            return result()

        if id_column is not None:
            if id_column not in dataframe.columns:
                # Pemeriksaan ID terperinci dilakukan pada bagian 5.
                # Jangan berhenti agar test ID integrity dan overlap
                # tetap dicatat dalam readiness certificate.
                pass

            elif id_column in declared_roles:
                record(
                    "feature_selection",
                    "BLOCKED",
                    "Kolom ID tidak boleh dideklarasikan sebagai fitur model.",
                )
                return result()

        # 4. Universal schema profiling.
        schema_declarations = dict(declared_roles)

        # Hanya deklarasikan ID sebagai identifier jika kolomnya
        # benar-benar tersedia pada training DataFrame.
        if (
            isinstance(id_column, str)
            and id_column in dataframe.columns
        ):
            schema_declarations[id_column] = "identifier"

        try:
            schema_profile = UniversalSchemaProfiler(
                dataframe
            ).profile(
                target_column=target_column,
                declared_roles=schema_declarations,
            )
        except (TypeError, ValueError) as exc:
            record("schema_profile", "BLOCKED", str(exc))
            return result()

        profiles = {
            item["column"]: item
            for item in schema_profile["columns"]
        }

        unresolved = []
        unsupported = []
        mixed = []

        for column in feature_columns:
            item = profiles[column]
            role = item["semantic_role"]
            physical_type = item["physical_type"]

            if role not in self.SUPPORTED_FEATURE_ROLES:
                unresolved.append({
                    "column": column,
                    "semantic_role": role,
                    "reason": item["reasons"],
                })
                continue

            if physical_type not in self.SUPPORTED_PHYSICAL_TYPES:
                unsupported.append({
                    "column": column,
                    "physical_type": physical_type,
                })
                continue

            if physical_type == "mixed":
                mixed.append(column)
                continue

            if role == "numerical" and physical_type != "numeric":
                unsupported.append({
                    "column": column,
                    "reason": "Numerical role requires numeric physical type.",
                })

            is_ordered_categorical = (
                isinstance(dataframe[column].dtype, pd.CategoricalDtype)
                and dataframe[column].dtype.ordered
            )

            if (
                role == "ordinal"
                and physical_type != "numeric"
                and not is_ordered_categorical
            ):
                unsupported.append({
                    "column": column,
                    "reason": (
                        "Ordinal role requires numeric or ordered "
                        "categorical physical type."
                    ),
                })

            roles[role].append(column)

        if unresolved or unsupported or mixed:
            record(
                "feature_schema",
                "BLOCKED",
                {
                    "unresolved_features": unresolved,
                    "unsupported_features": unsupported,
                    "mixed_type_features": mixed,
                },
            )
        else:
            record(
                "feature_schema",
                "PASS",
                {
                    "numerical": roles["numerical"],
                    "categorical": roles["categorical"],
                    "ordinal": roles["ordinal"],
                },
            )

        # 5. ID integrity.
        if id_column is None:
            record(
                "id_integrity",
                "NOT_APPLICABLE",
                "Tidak ada ID column yang ditentukan.",
            )
        elif not isinstance(id_column, str) or not id_column.strip():
            record(
                "id_integrity",
                "BLOCKED",
                "id_column harus berupa nama kolom string yang tidak kosong.",
            )
        elif id_column not in dataframe.columns:
            record(
                "id_integrity",
                "BLOCKED",
                {
                    "missing_column": id_column,
                    "dataset": "train",
                },
            )
        else:
            id_series = dataframe[id_column]
            missing_id_count = int(id_series.isna().sum())
            duplicate_id_count = int(
                id_series.dropna().duplicated().sum()
            )

            if missing_id_count or duplicate_id_count:
                record(
                    "id_integrity",
                    "BLOCKED",
                    {
                        "missing_ids": missing_id_count,
                        "duplicate_ids": duplicate_id_count,
                        "message": (
                            "ID training harus non-null dan unik."
                        ),
                    },
                )
            else:
                record(
                    "id_integrity",
                    "PASS",
                    {
                        "missing_ids": 0,
                        "duplicate_ids": 0,
                    },
                )

        # 6. Sample size and class distribution.
        if detected_task == "regression":
            if len(dataframe) < 3:
                record(
                    "sample_size",
                    "BLOCKED",
                    "Regression membutuhkan minimal tiga baris untuk split awal.",
                )
            else:
                record(
                    "sample_size",
                    "PASS",
                    {"rows": int(len(dataframe)), "minimum": 3},
                )

            record(
                "class_balance",
                "NOT_APPLICABLE",
                "Distribusi kelas hanya berlaku untuk classification.",
            )
        else:
            counts = target.value_counts()
            minority_count = int(counts.min())
            imbalance_ratio = float(counts.max() / counts.min())

            if minority_count < minimum_class_samples:
                record(
                    "sample_size",
                    "BLOCKED",
                    {
                        "minority_class_samples": minority_count,
                        "minimum_required": minimum_class_samples,
                    },
                )
            else:
                record(
                    "sample_size",
                    "PASS",
                    {
                        "rows": int(len(dataframe)),
                        "minority_class_samples": minority_count,
                    },
                )

            if imbalance_ratio >= 3 and not (
                isinstance(class_imbalance_strategy, str)
                and class_imbalance_strategy.strip()
            ):
                record(
                    "class_balance",
                    "BLOCKED",
                    {
                        "imbalance_ratio": imbalance_ratio,
                        "message": (
                            "Distribusi kelas tidak seimbang. "
                            "Tentukan strategi penanganan secara eksplisit."
                        ),
                    },
                )
            else:
                record(
                    "class_balance",
                    "PASS",
                    {
                        "imbalance_ratio": imbalance_ratio,
                        "strategy": class_imbalance_strategy,
                    },
                )

        # 7. Data quality checks on selected features and target only.
        quality_columns = feature_columns + [target_column]
        quality_df = dataframe[quality_columns].copy()
        numeric_quality_columns = quality_df.select_dtypes(
            include=["number"]
        ).columns
        quality_df.loc[:, numeric_quality_columns] = (
            quality_df.loc[:, numeric_quality_columns].replace(
                [np.inf, -np.inf], np.nan
            )
        )
        quality = DataQualityChecker(quality_df)

        missing = quality.check_missing()
        feature_missing = {
            column: value
            for column, value in missing.items()
            if column in feature_columns and value["count"] > 0
        }

        all_missing_features = [
            column
            for column in feature_columns
            if dataframe[column].isna().all()
        ]

        if all_missing_features:
            record(
                "missing_values",
                "BLOCKED",
                {
                    "all_missing_features": all_missing_features,
                    "feature_missing": feature_missing,
                },
            )
        elif feature_missing and missing_value_strategy != "median_constant":
            record(
                "missing_values",
                "BLOCKED",
                {
                    "feature_missing": feature_missing,
                    "required_strategy": "median_constant",
                    "configured_strategy": missing_value_strategy,
                },
            )
        else:
            record(
                "missing_values",
                "PASS",
                {
                    "feature_missing": feature_missing,
                    "strategy": (
                        "median_constant"
                        if feature_missing
                        else "none_required"
                    ),
                },
            )

        duplicate_count = quality.check_duplicates()["duplicate_rows"]
        duplicate_reason = reviewed_reason("duplicate_rows")

        if duplicate_count and duplicate_reason:
            record(
                "duplicate_rows",
                "REVIEWED",
                {
                    "count": duplicate_count,
                    "review_rationale": duplicate_reason,
                },
            )
        elif duplicate_count:
            record(
                "duplicate_rows",
                "WARNING",
                {
                    "count": duplicate_count,
                    "message": (
                        "Baris duplikat dipertahankan; skor bisa terlalu "
                        "tinggi jika kembarannya jatuh di partisi lain."
                    ),
                },
            )
        else:
            record(
                "duplicate_rows",
                "PASS",
                {
                    "count": 0,
                    "review_rationale": None,
                },
            )

        constants = [
            column
            for column in quality.check_constant_columns()
            if column in feature_columns
        ]

        if constants:
            record(
                "constant_features",
                "BLOCKED",
                f"Fitur konstan harus dihapus atau ditinjau: {constants}",
            )
        else:
            record(
                "constant_features",
                "PASS",
                "Tidak ada fitur konstan yang dipilih.",
            )

        outliers = quality.check_outliers(
            exclude_columns=[target_column]
        )
        outlier_columns = {
            column: details
            for column, details in outliers.items()
            if details["outlier_count"] > 0
        }
        outlier_reason = reviewed_reason("outliers")

        if outlier_columns and outlier_reason:
            record(
                "outliers",
                "REVIEWED",
                {
                    "findings": outlier_columns,
                    "review_rationale": outlier_reason,
                },
            )
        elif outlier_columns:
            record(
                "outliers",
                "WARNING",
                {
                    "findings": outlier_columns,
                    "message": (
                        "Outlier dipertahankan; periksa apakah nilainya "
                        "memang valid."
                    ),
                },
            )
        else:
            record(
                "outliers",
                "PASS",
                {
                    "findings": {},
                    "review_rationale": None,
                },
            )

        copies = find_target_copies(
            quality_df, target_column, detected_task
        )
        proven = [item for item in copies if item["level"] == "proven"]
        leakage = copies + quality.check_potential_leakage(target_column)
        leakage_reason = reviewed_reason("potential_leakage")

        if leakage and leakage_reason:
            record(
                "potential_leakage",
                "REVIEWED",
                {
                    "findings": leakage,
                    "review_rationale": leakage_reason,
                },
            )
        elif proven:
            record(
                "potential_leakage",
                "BLOCKED",
                {
                    "findings": leakage,
                    "resolution_required": (
                        "Keluarkan kolom yang isinya menyalin target: "
                        f"{[item['column'] for item in proven]}"
                    ),
                },
            )
        elif leakage:
            record(
                "potential_leakage",
                "WARNING",
                {
                    "findings": leakage,
                    "message": (
                        "Periksa apakah fitur ini sudah diketahui sebelum "
                        "target terjadi."
                    ),
                },
            )
        else:
            record(
                "potential_leakage",
                "PASS",
                {
                    "findings": [],
                    "review_rationale": None,
                },
            )

        # 8. Optional test ID integrity and train-test overlap.
        if test_dataframe is None:
            record(
                "test_id_integrity",
                "NOT_APPLICABLE",
                "Tidak ada test dataset yang diberikan.",
            )
            record(
                "train_test_id_overlap",
                "NOT_APPLICABLE",
                "Pemeriksaan overlap memerlukan test dataset.",
            )

        elif not isinstance(test_dataframe, pd.DataFrame):
            details = "test_dataframe harus berupa pandas DataFrame."
            record("test_id_integrity", "BLOCKED", details)
            record("train_test_id_overlap", "BLOCKED", details)

        elif id_column is None:
            record(
                "test_id_integrity",
                "NOT_APPLICABLE",
                "Tidak ada ID column yang ditentukan.",
            )
            record(
                "train_test_id_overlap",
                "NOT_APPLICABLE",
                "Tidak ada ID column yang ditentukan.",
            )

        elif not isinstance(id_column, str) or not id_column.strip():
            details = "id_column harus berupa string yang tidak kosong."
            record("test_id_integrity", "BLOCKED", details)
            record("train_test_id_overlap", "BLOCKED", details)

        elif id_column not in test_dataframe.columns:
            details = {
                "missing_column": id_column,
                "dataset": "test",
            }
            record("test_id_integrity", "BLOCKED", details)
            record("train_test_id_overlap", "BLOCKED", details)

        else:
            test_ids = test_dataframe[id_column]
            test_missing_count = int(test_ids.isna().sum())
            test_duplicate_count = int(
                test_ids.dropna().duplicated().sum()
            )

            if test_missing_count or test_duplicate_count:
                record(
                    "test_id_integrity",
                    "BLOCKED",
                    {
                        "missing_ids": test_missing_count,
                        "duplicate_ids": test_duplicate_count,
                        "message": (
                            "ID test harus non-null dan unik."
                        ),
                    },
                )
            else:
                record(
                    "test_id_integrity",
                    "PASS",
                    {
                        "missing_ids": 0,
                        "duplicate_ids": 0,
                    },
                )

            if id_column not in dataframe.columns:
                record(
                    "train_test_id_overlap",
                    "BLOCKED",
                    {
                        "missing_column": id_column,
                        "dataset": "train",
                    },
                )
            else:
                try:
                    overlap_result = (
                        DataQualityChecker(dataframe)
                        .check_train_test_id_overlap(
                            test_dataframe,
                            id_column,
                        )
                    )

                    if overlap_result["has_overlap"]:
                        record(
                            "train_test_id_overlap",
                            "BLOCKED",
                            overlap_result,
                        )
                    else:
                        record(
                            "train_test_id_overlap",
                            "PASS",
                            overlap_result,
                        )

                except (TypeError, ValueError) as exc:
                    record(
                        "train_test_id_overlap",
                        "BLOCKED",
                        {
                            "message": (
                                "Pemeriksaan ID overlap tidak dapat "
                                "diselesaikan."
                            ),
                            "error": str(exc),
                        },
                    )

        # 8. Optional test dataset compatibility.
        if test_dataframe is None:
            record(
                "test_schema",
                "NOT_APPLICABLE",
                "Tidak ada test dataset yang diberikan.",
            )
        elif not isinstance(test_dataframe, pd.DataFrame):
            record(
                "test_schema",
                "BLOCKED",
                "test_dataframe harus berupa pandas DataFrame.",
            )
        elif test_dataframe.columns.duplicated().any():
            record(
                "test_schema",
                "BLOCKED",
                "Test dataset memiliki nama kolom duplikat.",
            )
        else:
            missing_test_features = sorted(
                set(feature_columns) - set(test_dataframe.columns)
            )

            physical_mismatches = []
            for column in feature_columns:
                if column not in test_dataframe.columns:
                    continue
                train_type = profiles[column]["physical_type"]
                test_type = UniversalSchemaProfiler(
                    test_dataframe
                )._physical_type(test_dataframe[column])

                if train_type != test_type:
                    physical_mismatches.append({
                        "column": column,
                        "train_type": train_type,
                        "test_type": test_type,
                    })

            if missing_test_features or physical_mismatches:
                record(
                    "test_schema",
                    "BLOCKED",
                    {
                        "missing_test_features": missing_test_features,
                        "physical_type_mismatches": physical_mismatches,
                    },
                )
            else:
                record(
                    "test_schema",
                    "PASS",
                    "Seluruh fitur terpilih tersedia dengan tipe fisik yang sesuai.",
                )

        return result()
