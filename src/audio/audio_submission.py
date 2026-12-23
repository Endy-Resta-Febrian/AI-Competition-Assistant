"""Phase 7.6 - Submission files for audio classification.

Input is a FILE-level prediction table (one row per audio file, as made
by the Phase 7.4 / 7.5 prediction code with ``level="file"``): columns
``row``, ``relative_path`` and ``prediction`` (optionally ``proba_*``).

* ``AudioSubmissionConfig``: id / target column names, where the id comes
  from (``filename``, ``stem``, ``relative_path``, ``row`` or ``auto``),
  optional label mapping and allowed labels.
* ``audio_file_ids``: id strings for each prediction row.
* ``build_audio_submission``: submission DataFrame. With a sample
  submission, ``id_source="auto"`` picks the id kind whose id set matches
  the sample exactly, and the sample's row order and column order are
  used. Without one, ``auto`` means ``filename``.
* ``validate_audio_submission``: row count, id set, unique ids, no missing
  targets, allowed labels.
* ``save_audio_submission``: writes the CSV, never overwrites by default,
  and reads it back to check it.

Test labels are never read here: only predictions are used.
"""



from src.media_common.submission import (  # noqa: F401  (earlier names stay importable)
    ID_SOURCES,
    SubmissionConfig as AudioSubmissionConfig,
    build_submission as build_audio_submission,
    file_ids as audio_file_ids,
    read_sample_submission,
    save_submission as save_audio_submission,
    validate_submission as validate_audio_submission,
)

__all__ = [
    "ID_SOURCES",
    "AudioSubmissionConfig",
    "audio_file_ids",
    "build_audio_submission",
    "read_sample_submission",
    "save_audio_submission",
    "validate_audio_submission",
]
