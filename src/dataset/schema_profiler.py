import re

import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
)


class UniversalSchemaProfiler:
    """Read-only profiling of physical column types and semantic roles."""

    VALID_ROLES = {
        "identifier",
        "numerical",
        "categorical",
        "ordinal",
        "datetime",
        "text",
        "target",
        "unknown",
    }

    IDENTIFIER_NAMES = {
        "id", "uuid", "guid", "index",
        "claim_id", "patient_id", "record_id",
        "customer_id", "user_id", "transaction_id",
    }

    IDENTIFIER_SUFFIXES = ("_id", "_uuid", "_guid")

    NUMERICAL_NAME_HINTS = {
        "age", "amount", "price", "cost", "fee",
        "income", "revenue", "salary", "balance",
        "value", "quantity", "qty", "count", "total",
        "score", "rate", "ratio", "duration", "days",
        "los", "length", "width", "height", "weight",
        "temperature", "temp", "distance", "speed",
        "pressure", "volume", "mass", "measurement",
        "measure",
    }

    def __init__(self, dataframe):
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame.")

        if dataframe.columns.duplicated().any():
            duplicates = dataframe.columns[
                dataframe.columns.duplicated()
            ].tolist()
            raise ValueError(
                f"Duplicate DataFrame columns are not supported: {duplicates}"
            )

        self.df = dataframe

    @staticmethod
    def _normalized_name(column):
        return re.sub(r"[^a-z0-9]+", "_", str(column).lower()).strip("_")

    @staticmethod
    def _physical_type(series):
        dtype = series.dtype

        if is_bool_dtype(dtype):
            return "boolean"
        if is_datetime64_any_dtype(dtype):
            return "datetime"
        if is_numeric_dtype(dtype):
            return "numeric"
        if isinstance(dtype, pd.CategoricalDtype):
            return "categorical"

        # Inspect object values instead of assuming every object is text.
        if pd.api.types.is_object_dtype(dtype):
            from numbers import Number

            values = series.dropna()

            if values.empty:
                return "other"

            items = values.tolist()

            if all(isinstance(value, str) for value in items):
                return "string"

            if all(isinstance(value, bool) for value in items):
                return "boolean"

            if all(
                isinstance(value, Number) and not isinstance(value, bool)
                for value in items
            ):
                return "numeric"

            if len({type(value) for value in items}) > 1:
                return "mixed"

            return "other"

        if pd.api.types.is_string_dtype(dtype):
            return "string"

        return "other"

    @staticmethod
    def _is_datetime_string(series):
        values = series.dropna()

        if values.empty:
            return False

        sample = values.astype(str).head(100)

        date_pattern = re.compile(
            r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}"
            r"|^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}"
        )

        if not sample.map(
            lambda value: bool(date_pattern.search(value.strip()))
        ).all():
            return False

        parsed = pd.to_datetime(sample, errors="coerce")
        return float(parsed.notna().mean()) >= 0.9

    def _infer_role(self, column, series):
        name = self._normalized_name(column)
        values = series.dropna()
        unique_count = int(series.nunique(dropna=True))
        row_count = len(series)
        unique_ratio = (
            unique_count / len(values) if len(values) else 0.0
        )
        physical_type = self._physical_type(series)

        reasons = []
        warnings = []
        confidence = 0.0

        if name in self.IDENTIFIER_NAMES or name.endswith(
            self.IDENTIFIER_SUFFIXES
        ):
            return (
                "identifier",
                0.99,
                ["Nama kolom menunjukkan identifier."],
                warnings,
            )

        if values.empty:
            return (
                "unknown",
                0.0,
                ["Kolom tidak memiliki nilai non-null."],
                ["Peran kolom tidak dapat ditentukan."],
            )

        if physical_type == "datetime":
            return (
                "datetime",
                0.99,
                ["Dtype kolom merupakan datetime."],
                warnings,
            )

        if physical_type == "boolean":
            return (
                "categorical",
                0.99,
                ["Kolom memiliki dtype boolean."],
                warnings,
            )

        categorical_name_hints = {
            "city", "country", "province", "district",
            "status", "type", "category", "class",
            "gender", "region", "department",
        }
        name_tokens = set(name.split("_"))

        if physical_type == "categorical":
            if bool(series.dtype.ordered):
                return (
                    "ordinal",
                    0.99,
                    ["Dtype categorical memiliki urutan yang dideklarasikan."],
                    warnings,
                )

            return (
                "categorical",
                0.99,
                ["Dtype kolom merupakan categorical tanpa urutan."],
                warnings,
            )

        if physical_type == "string":
            if self._is_datetime_string(series):
                return (
                    "datetime",
                    0.90,
                    ["Nilai string konsisten dengan format tanggal."],
                    warnings,
                )

            if name_tokens & categorical_name_hints:
                return (
                    "categorical",
                    0.90,
                    ["Nama kolom menunjukkan atribut kategorikal."],
                    warnings,
                )

            average_length = float(
                values.astype(str).str.len().mean()
            )

            # Long free-text values are checked before cardinality.
            if average_length >= 30:
                return (
                    "text",
                    0.85,
                    ["Rata-rata panjang nilai menunjukkan kemungkinan teks bebas."],
                    warnings,
                )

            if (
                row_count > 0
                and unique_ratio >= 0.98
                and unique_count >= 20
            ):
                return (
                    "unknown",
                    0.55,
                    ["Hampir seluruh nilai string bersifat unik."],
                    [
                        "Identifier potensial atau kategori ber-cardinality "
                        "tinggi; perlu konfirmasi pengguna."
                    ],
                )

            if unique_count <= 50 and unique_ratio <= 0.05:
                return (
                    "categorical",
                    0.80,
                    ["Sedikit nilai string yang berulang di banyak baris."],
                    warnings,
                )

            return (
                "unknown",
                0.50,
                ["Bukti semantik string belum cukup untuk menentukan peran."],
                ["Perlu deklarasi peran secara eksplisit."],
            )

        if physical_type == "numeric":
            if (
                row_count > 0
                and unique_ratio >= 0.98
                and unique_count >= 20
            ):
                if (
                    pd.api.types.is_float_dtype(values)
                    and (values % 1 != 0).any()
                ):
                    return (
                        "numerical",
                        0.90,
                        ["Nilai pecahan menunjukkan pengukuran, bukan identifier."],
                        warnings,
                    )

                if name_tokens & self.NUMERICAL_NAME_HINTS:
                    return (
                        "numerical",
                        0.90,
                        [
                            "Tipe fisik numerik dan nama kolom "
                            "mengindikasikan atribut kuantitatif."
                        ],
                        [
                            "Cardinality numerik tinggi; periksa "
                            "kemungkinan identifier yang belum dikenali."
                        ],
                    )

                return (
                    "unknown",
                    0.55,
                    ["Hampir seluruh nilai numerik bersifat unik."],
                    [
                        "Identifier potensial atau pengukuran kontinu; "
                        "perlu konfirmasi pengguna."
                    ],
                )

            return (
                "numerical",
                0.95,
                ["Kolom memiliki dtype numerik."],
                warnings,
            )

        return (
            "unknown",
            confidence,
            ["Tipe fisik belum didukung untuk inferensi peran."],
            ["Perlu deklarasi peran secara eksplisit."],
        )

    def profile(self, target_column=None, declared_roles=None):
        if declared_roles is None:
            declared_roles = {}
        elif not isinstance(declared_roles, dict):
            raise TypeError("declared_roles must be a dictionary.")

        if target_column is not None and target_column not in self.df.columns:
            raise ValueError(
                f"Target column '{target_column}' does not exist."
            )

        unknown_columns = set(declared_roles) - set(self.df.columns)
        if unknown_columns:
            raise ValueError(
                f"Declared columns do not exist: {sorted(unknown_columns)}"
            )

        invalid_roles = {
            column: role
            for column, role in declared_roles.items()
            if role not in self.VALID_ROLES
        }
        if invalid_roles:
            raise ValueError(
                f"Invalid declared roles: {invalid_roles}"
            )

        columns = []

        for column in self.df.columns:
            series = self.df[column]
            physical_type = self._physical_type(series)
            role, confidence, reasons, warnings = self._infer_role(
                column, series
            )

            if column == target_column:
                role = "target"
                confidence = 1.0
                reasons = ["Kolom ditetapkan sebagai target secara eksplisit."]
                warnings = []
            elif column in declared_roles:
                role = declared_roles[column]
                confidence = 1.0
                reasons = ["Peran ditetapkan secara eksplisit."]
                warnings = []

            non_null_count = int(series.notna().sum())
            missing_count = int(series.isna().sum())
            unique_count = int(series.nunique(dropna=True))

            columns.append({
                "column": str(column),
                "physical_type": physical_type,
                "semantic_role": role,
                "confidence": float(confidence),
                "reasons": reasons,
                "warnings": warnings,
                "row_count": int(len(series)),
                "non_null_count": non_null_count,
                "missing_count": missing_count,
                "missing_ratio": float(
                    missing_count / len(series) if len(series) else 0.0
                ),
                "unique_count": unique_count,
                "unique_ratio": float(
                    unique_count / non_null_count
                    if non_null_count else 0.0
                ),
            })

        return {
            "schema_version": "1.0",
            "shape": {
                "rows": int(self.df.shape[0]),
                "columns": int(self.df.shape[1]),
            },
            "columns": columns,
        }
