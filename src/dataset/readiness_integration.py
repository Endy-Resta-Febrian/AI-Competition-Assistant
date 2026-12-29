from src.dataset.readiness_gate import UniversalDatasetReadinessGate


VALID_ROLES = {"numerical", "categorical", "ordinal"}


def normalize_feature_roles(feature_roles):
    if feature_roles is None:
        return {}

    if not isinstance(feature_roles, dict):
        raise TypeError("feature_roles harus berupa dictionary.")

    unknown_roles = set(feature_roles) - VALID_ROLES
    if unknown_roles:
        raise ValueError(
            f"Feature roles tidak dikenal: {sorted(unknown_roles)}"
        )

    declared = {}

    for role, columns in feature_roles.items():
        if (
            not isinstance(columns, list)
            or any(
                not isinstance(column, str) or not column.strip()
                for column in columns
            )
            or len(columns) != len(set(columns))
        ):
            raise ValueError(
                f"feature_roles.{role} harus berupa daftar "
                "nama kolom unik dan tidak kosong."
            )

        for column in columns:
            if column in declared:
                raise ValueError(
                    f"Kolom '{column}' tumpang tindih antar feature roles."
                )
            declared[column] = role

    return declared


def create_readiness_certificate(
    dataframe,
    target,
    task_type,
    feature_roles=None,
    feature_columns=None,
    id_column=None,
    excluded_columns=None,
    test_dataframe=None,
    reviewed_findings=None,
    class_imbalance_strategy=None,
):
    declared_roles = normalize_feature_roles(feature_roles)

    if feature_roles is not None:
        excluded = set(excluded_columns or [])
        if id_column is not None:
            excluded.add(id_column)

        expected_features = (
            list(feature_columns)
            if feature_columns is not None
            else [
                column for column in dataframe.columns
                if column != target and column not in excluded
            ]
        )

        declared_columns = set(declared_roles)
        expected_column_set = set(expected_features)

        unknown_columns = declared_columns - set(dataframe.columns)
        if unknown_columns:
            raise ValueError(
                "Kolom fitur tidak ditemukan dalam dataset: "
                f"{sorted(unknown_columns)}"
            )

        extra_columns = declared_columns - expected_column_set
        if extra_columns:
            raise ValueError(
                "Deklarasi role memuat kolom yang bukan fitur terpilih: "
                f"{sorted(extra_columns)}"
            )

        missing_roles = expected_column_set - declared_columns
        if missing_roles:
            raise ValueError(
                "Deklarasi feature_roles belum mencakup seluruh fitur: "
                f"{sorted(missing_roles)}"
            )

        import pandas as pd

        for role in ("numerical", "ordinal"):
            for column in feature_roles.get(role, []):
                dtype = dataframe[column].dtype

                is_numeric = pd.api.types.is_numeric_dtype(dtype)

                is_ordered_categorical = (
                    isinstance(dtype, pd.CategoricalDtype)
                    and dtype.ordered
                )

                if role == "numerical" and not is_numeric:
                    raise ValueError(
                        f"Fitur '{column}' pada role numerical "
                        "harus bertipe numerik."
                    )

                if role == "ordinal" and not (
                    is_numeric or is_ordered_categorical
                ):
                    raise ValueError(
                        f"Fitur '{column}' pada role ordinal harus "
                        "bertipe numerik atau ordered categorical "
                        "(CategoricalDtype dengan ordered=True)."
                    )

    result = UniversalDatasetReadinessGate().evaluate(
        dataframe=dataframe,
        target_column=target,
        task_type=task_type,
        feature_columns=feature_columns,
        id_column=id_column,
        excluded_columns=excluded_columns,
        declared_roles=declared_roles,
        test_dataframe=test_dataframe,
        reviewed_findings=reviewed_findings,
        class_imbalance_strategy=class_imbalance_strategy,
    )

    certificate = result.to_dict()

    if not result.ready:
        blocked = {
            name: item["details"]
            for name, item in result.checks.items()
            if item["status"] == "BLOCKED"
        }

        raise ValueError(
            "Dataset readiness BLOCKED. Training/preprocessing "
            "tidak boleh dilanjutkan. "
            f"Masalah yang harus diselesaikan: {blocked}"
        )

    return certificate



def readiness_warnings(certificate):
    """One line per finding that did not stop the training."""
    lines = []
    for name, check in (certificate or {}).get("checks", {}).items():
        if check["status"] != "WARNING":
            continue
        details = check["details"]
        if "count" in details:
            what = f"{details['count']} baris"
        else:
            findings = details["findings"]
            columns = (
                findings if isinstance(findings, dict)
                else dict.fromkeys(item["column"] for item in findings)
            )
            what = ", ".join(map(str, columns))
        lines.append(f"{name}: {what}. {details['message']}")
    return lines


def resolve_readiness_certificate(
    dataframe,
    target,
    task_type,
    readiness_certificate=None,
    id_column=None,
    excluded_columns=None,
    allow_target_alias=False,
):
    """
    Validate and reuse an existing READY certificate.

    Target aliases are intended for internal CV/final-evaluation
    pipelines where the target column receives a temporary name.
    Feature names and order must remain unchanged.
    """
    import pandas as pd

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("dataframe harus berupa pandas DataFrame.")

    if readiness_certificate is None:
        raise ValueError(
            "Readiness certificate wajib diberikan untuk resolver."
        )

    if hasattr(readiness_certificate, "to_dict"):
        readiness_certificate = readiness_certificate.to_dict()

    if not isinstance(readiness_certificate, dict):
        raise TypeError("Readiness certificate harus berupa dictionary.")

    if (
        readiness_certificate.get("status") != "READY"
        or readiness_certificate.get("ready") is not True
    ):
        raise ValueError(
            "Training diblokir: readiness certificate bukan READY."
        )

    certified_target = readiness_certificate.get("target_column")

    if target != certified_target and not allow_target_alias:
        raise ValueError(
            "Target berbeda dari readiness certificate."
        )

    if task_type != readiness_certificate.get("task_type"):
        raise ValueError(
            "Task type berbeda dari readiness certificate."
        )

    if target not in dataframe.columns:
        raise ValueError(
            f"Target pipeline '{target}' tidak ditemukan."
        )

    target_values = dataframe[target]

    if target_values.isna().any() or target_values.nunique() < 2:
        raise ValueError(
            "Target pipeline kosong, memiliki missing value, "
            "atau kurang dari dua nilai unik."
        )

    if task_type == "classification":
        variant = (
            "binary" if target_values.nunique() == 2
            else "multiclass"
        )
        if variant != readiness_certificate.get("task_variant"):
            raise ValueError(
                "Task variant berbeda dari readiness certificate."
            )

    elif task_type == "regression":
        numeric_target = pd.to_numeric(
            target_values, errors="coerce"
        )
        if numeric_target.isna().any():
            raise ValueError(
                "Target regression pipeline harus numerik dan valid."
            )

    else:
        raise ValueError(f"Task type tidak valid: {task_type}")

    excluded_columns = list(excluded_columns or [])

    expected_columns = [
        column for column in dataframe.columns
        if column != target
        and column != id_column
        and column not in excluded_columns
    ]

    certified_columns = readiness_certificate.get("feature_columns")

    if (
        not isinstance(certified_columns, list)
        or certified_columns != expected_columns
    ):
        raise ValueError(
            "Kolom atau urutan fitur berbeda dari readiness certificate. "
            f"Expected={certified_columns}, actual={expected_columns}"
        )

    feature_roles = readiness_certificate.get("feature_roles")

    if not isinstance(feature_roles, dict):
        raise ValueError(
            "Readiness certificate tidak memiliki feature_roles."
        )

    role_columns = []

    for role in ("numerical", "categorical", "ordinal"):
        columns = feature_roles.get(role)

        if not isinstance(columns, list):
            raise ValueError(
                f"Readiness certificate tidak memiliki role list '{role}'."
            )

        role_columns.extend(columns)

    if (
        len(role_columns) != len(set(role_columns))
        or set(role_columns) != set(certified_columns)
    ):
        raise ValueError(
            "Feature roles dalam readiness certificate tidak konsisten."
        )

    return readiness_certificate
