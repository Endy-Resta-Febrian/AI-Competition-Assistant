"""Prediction and submission (Stage 14).

Phase 14.6 (``pipeline.py``): ``run_stage14_report`` writes the one-stop report (status
and next command); the read-only agent tools are in ``src/agent/prediction_submission_tools.py``
and the orchestrator command is ``/submission``.

Phase 14.5 (``ledger.py``, ``blend.py``): an append-only, hash-chained ledger of
prepared / submitted / scored events (submitted and scored are reported by the
person; nothing is uploaded), and blending of COMPLETED predictions with weights
from the validation split only.

Phase 14.4 (``validation.py``): ``validate_submission`` guards a built submission
(record, shape, cells, numbers, labels, duplicates, distribution against the
validation split) and writes ``submission_validation.json``;
``validation_is_current`` says whether that decision still fits the file.

Phase 14.3 (``mapping.py``): ``propose_map``, ``check_submission_map`` and
``build_submission_file`` turn the test predictions into a file in the shape of
a ``sample_submission`` (columns, ids and their order, label mapping,
probabilities), as a local file only.

Phase 14.2 (``inference.py``): the dry run ``plan_prediction`` (libraries, test
rows, checkpoint, memory and time estimate), ``execute_prediction`` /
``resume_prediction`` (batches, partial file, stop, resume),
``check_determinism``. The shared layer never loads a model itself: the
loader you give does.

Phase 14.1: the prediction contract (``contract.py``). ``validate_predict_spec``
checks a prediction spec (the Stage 13 run it comes from: COMPLETED,
validation summary unchanged, its own spec and compliance decision still
valid, checkpoint hash; the test manifest SHA-256 and ids; no overlap
with the training data); ``init_prediction`` creates the PLANNED
prediction folder; ``update_prediction`` moves its status;
``check_test_predictions`` checks a test prediction file
(``aica-test-predictions/1``). The contract itself predicts nothing.
"""

from src.prediction_submission.pipeline import build_report, render_summary, run_stage14_report
from src.prediction_submission.blend import BlendError, create_blend, plan_blend
from src.prediction_submission.ledger import (
    LedgerError,
    ledger_summary,
    read_ledger,
    record_event,
    record_prepared,
    verify_ledger,
)
from src.prediction_submission.validation import (
    ValidationError,
    validate_file,
    validate_submission,
    validation_is_current,
)
from src.prediction_submission.mapping import (
    MappingError,
    build_submission_file,
    check_submission_map,
    check_submission_record,
    propose_map,
)
from src.prediction_submission.inference import (
    InferenceError,
    check_determinism,
    execute_prediction,
    plan_prediction,
    prediction_status,
    request_stop,
    resume_prediction,
    stop_prediction,
)
from src.prediction_submission.contract import (
    PredictionError,
    check_prediction_folder,
    check_test_predictions,
    example_spec,
    init_prediction,
    load_spec,
    read_metadata,
    read_test_predictions,
    resolve_source,
    spec_from_source,
    update_prediction,
    validate_predict_spec,
    write_test_predictions,
)

__all__ = ["build_report", "render_summary", "run_stage14_report", "BlendError", "LedgerError", "create_blend", "plan_blend", "ledger_summary", "read_ledger",
           "record_event", "record_prepared", "verify_ledger", "ValidationError", "validate_file", "validate_submission", "validation_is_current",
           "MappingError", "build_submission_file", "check_submission_map", "check_submission_record",
           "propose_map", "InferenceError", "check_determinism", "execute_prediction", "plan_prediction", "prediction_status",
           "request_stop", "resume_prediction", "stop_prediction", "PredictionError", "check_prediction_folder", "check_test_predictions", "example_spec",
           "init_prediction", "load_spec", "read_metadata", "read_test_predictions", "resolve_source",
           "spec_from_source", "update_prediction", "validate_predict_spec", "write_test_predictions"]
