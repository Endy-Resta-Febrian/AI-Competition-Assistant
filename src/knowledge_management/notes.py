"""Human notes and safe vault sync (Stage 16, Phase 16.3).

Every note of a vault (Phase 16.2) has two regions:

* the managed region: the frontmatter, the block between
  ``<!-- aica:begin -->`` and ``<!-- aica:end -->`` and the ``## My notes``
  heading line. Only the tool writes it.
* your region: everything below the ``## My notes`` heading. Only you write it.

``read_vault_notes`` reads your text back (reads only). ``plan_sync`` compares
a new graph with a vault and says, note by note, what a sync would do;
``apply_sync`` does it. The rules:

* your region is copied byte for byte; it is never rewritten, moved or lost
* a managed region is replaced only when it is exactly what the tool wrote
  last time (its SHA-256 is in ``.aica-vault.json``); if you edited it, or a
  marker or the heading is gone, the note is a conflict and is not touched
* a note that is new in the graph is written only where no file exists; a file
  you made under that name is a conflict and is not touched
* a note whose item left the graph is kept as it is (reported as retired);
  nothing is ever deleted
* a missing managed note (you deleted it) is written again
* a managed region that already matches the new graph counts as unchanged,
  so a sync that stopped half way can simply be run again
* every file is re-read just before it is written; if it changed since the
  plan, it is skipped as a conflict. Writes go to a temporary file in the
  same folder and then replace the note in one step

Nothing is run, no network, no AI model. Your text is never copied anywhere
else: the vault record keeps only SHA-256 values.
"""

import hashlib
import json
import os
from pathlib import Path, PurePosixPath

from src.knowledge_management import vault as kv

PHASE_16_3 = "16.3"
HEADING_LINE = kv.MY_NOTES + "\n"
BOM = b"\xef\xbb\xbf"
ACTIONS = ("unchanged", "update", "create", "restore", "retired", "conflict")


class NotesError(kv.VaultError):
    """The vault cannot be read or synced."""


def _sha_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_note(text):
    """``(managed, mine)`` of a note in LF form, or ``(None, reason)``.

    ``managed`` ends with the ``## My notes`` line; ``mine`` is everything after it.
    """
    begin, end = text.count(kv.BEGIN), text.count(kv.END)
    if begin == 0 and end == 0:
        return None, "no aica block markers"
    first_end = text.find(kv.END)
    if text.find(kv.BEGIN) < 0 or text.find(kv.BEGIN) > first_end:
        return None, "the aica block markers are out of order"
    heading = text.find("\n" + HEADING_LINE, first_end)
    if heading < 0:
        if text.endswith("\n" + kv.MY_NOTES):
            return text + "\n", ""
        return None, f"the '{kv.MY_NOTES}' heading below the block is missing"
    cut = heading + 1 + len(HEADING_LINE)
    managed = text[:cut]
    if managed.count(kv.BEGIN) != 1 or managed.count(kv.END) != 1:
        return None, "the aica block markers appear more than once above your notes"
    return managed, text[cut:]


def _decode(data):
    """``(lf_text, style)`` where style keeps the BOM and line endings of the file."""
    bom = data.startswith(BOM)
    if bom:
        data = data[len(BOM):]
    text = data.decode("utf-8")
    crlf = text.count("\r\n")
    lf = text.count("\n") - crlf
    if crlf and lf:
        raise ValueError("mixed line endings")
    if "\r" in text.replace("\r\n", ""):
        raise ValueError("a lone carriage return")
    return text.replace("\r\n", "\n"), {"bom": bom, "crlf": crlf > 0}


def _encode(text, style):
    if style["crlf"]:
        text = text.replace("\n", "\r\n")
    data = text.encode("utf-8")
    return BOM + data if style["bom"] else data


def _safe_rel(rel):
    """True for a plain relative path inside the vault (``Runs/x.md``)."""
    if not isinstance(rel, str) or not rel or "\\" in rel or ":" in rel:
        return False
    path = PurePosixPath(rel)
    return not path.is_absolute() and all(part not in ("", ".", "..") for part in path.parts) \
        and path.suffix == ".md"


def read_record(folder):
    """The vault record ``.aica-vault.json``, checked. Raises ``NotesError``."""
    path = Path(folder) / kv.VAULT_FILE
    try:
        record = json.loads(path.read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise NotesError(f"{path}: cannot read the vault record: {type(error).__name__}") from error
    if not isinstance(record, dict) or record.get("schema") != kv.VAULT_SCHEMA or not isinstance(record.get("files"), dict):
        raise NotesError(f"{path} is not a vault record ({kv.VAULT_SCHEMA})")
    managed = record.get("managed", {})
    if not isinstance(managed, dict):
        raise NotesError(f"{path}: 'managed' is not a table")
    for rel, sha in list(record["files"].items()) + list(managed.items()):
        if not _safe_rel(rel) or not isinstance(sha, str) or len(sha) != 64:
            raise NotesError(f"{path}: unsafe or bad entry {rel!r}; nothing was read or written")
    retired = record.get("retired", [])
    if not isinstance(retired, list) or not all(r in record["files"] for r in retired):
        raise NotesError(f"{path}: 'retired' must list recorded notes")
    return record


def _managed_ok(record, rel, managed):
    """Is ``managed`` exactly what the tool wrote last time for ``rel``?"""
    if rel in record.get("managed", {}):
        return _sha_text(managed) == record["managed"][rel]
    # A Phase 16.2 record keeps only the SHA-256 of the whole note, which was
    # written with an empty "My notes" region: managed text + one blank line.
    return _sha_text(managed + "\n") == record["files"].get(rel)


def _inspect(folder, record, rel):
    """State of one recorded note on disk: ``{state, data, managed, mine, style, reason}``."""
    target = Path(folder) / rel
    if not target.is_file():
        return {"state": "missing"}
    data = target.read_bytes()
    try:
        text, style = _decode(data)
    except (UnicodeDecodeError, ValueError) as error:
        reason = "not UTF-8" if isinstance(error, UnicodeDecodeError) else str(error)
        return {"state": "conflict", "data": data, "reason": reason}
    managed, mine = split_note(text)
    if managed is None:
        return {"state": "conflict", "data": data, "reason": mine}
    if not _managed_ok(record, rel, managed):
        return {"state": "conflict", "data": data, "reason": "the managed region (frontmatter, block or heading) was edited",
                "managed": managed, "mine": mine, "style": style}
    return {"state": "ok", "data": data, "managed": managed, "mine": mine, "style": style}


def read_vault_notes(folder):
    """Your text in every recorded note. Reads only.

    Returns ``{"notes": [{path, state, lines, chars, text, reason}], "with_text": n, "conflicts": n}``
    where ``state`` is ``ok``, ``conflict`` or ``missing``; ``text`` is your region (``""`` if none).
    """
    record = read_record(folder)
    rows = []
    for rel in sorted(record["files"]):
        info = _inspect(folder, record, rel)
        body = (info.get("mine") or "").strip("\n")
        rows.append({"path": rel, "state": info["state"], "text": body,
                     "lines": len(body.split("\n")) if body.strip() else 0, "chars": len(body.strip()),
                     "reason": info.get("reason", ""), "retired": rel in record.get("retired", [])})
    return {"notes": rows, "with_text": sum(1 for r in rows if r["chars"]),
            "conflicts": sum(1 for r in rows if r["state"] == "conflict")}


def _adoptable(target, new_managed):
    """SHA-256 of a file that is not in the record but holds exactly the managed region this graph gives
    (an earlier sync wrote it and stopped before its record was saved), else ``None``."""
    if not target.is_file():
        return None
    data = target.read_bytes()
    try:
        managed, _ = split_note(_decode(data)[0])
    except (UnicodeDecodeError, ValueError):
        return None
    return hashlib.sha256(data).hexdigest() if managed == new_managed else None


def plan_sync(graph, folder, reset=()):
    """What a sync of ``graph`` into the vault ``folder`` would do. Reads only.

    Returns ``{"actions": [{path, action, reason, keeps_text}], "counts": {...}, "graph_sha256": ...}``;
    ``action`` is one of ``ACTIONS``. The plan also holds the new text of each note to write (``_writes``).
    ``reset`` lists conflict notes whose edited managed region may be replaced (your region is kept);
    a note with a missing marker or heading cannot be reset, because the start of your text is unknown.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise NotesError(f"vault folder not found: {folder}")
    record = read_record(folder)
    files = kv.plan_vault(graph)
    reset = set(reset)
    unknown = sorted(reset - set(record["files"]))
    if unknown:
        raise NotesError(f"--reset names a note that is not in the vault record: {unknown[0]}")
    actions, writes, drop, keep, adopt = [], {}, [], {}, {}
    for rel in sorted(set(files) | set(record["files"])):
        new = files.get(rel)
        if new is not None:
            new_managed, empty = split_note(new)
            assert new_managed is not None and empty == "\n", rel
        if rel not in record["files"]:
            target = folder / rel
            adopted = _adoptable(target, new_managed)
            if adopted is not None:
                keep[rel] = _sha_text(new_managed)
                adopt[rel] = adopted
                actions.append({"path": rel, "action": "unchanged", "reason": "already written by an earlier sync",
                                "keeps_text": False})
            elif target.exists():
                actions.append({"path": rel, "action": "conflict", "reason": "a file you made has the name of a new note",
                                "keeps_text": False})
            else:
                actions.append({"path": rel, "action": "create", "reason": "new in the graph", "keeps_text": False})
                writes[rel] = {"text": new, "managed": new_managed, "style": {"bom": False, "crlf": False}, "before": None}
            continue
        info = _inspect(folder, record, rel)
        if new is None:
            if info["state"] == "missing":
                reason = "the item left the graph and the note is gone; dropped from the vault record"
                drop.append(rel)
            else:
                reason = "the item is no longer in the graph; the note is kept as it is"
            actions.append({"path": rel, "action": "retired", "reason": reason, "keeps_text": info["state"] != "missing"})
            continue
        if info["state"] == "missing":
            actions.append({"path": rel, "action": "restore", "reason": "a recorded note is missing; it is written again",
                            "keeps_text": False})
            writes[rel] = {"text": new, "managed": new_managed, "style": {"bom": False, "crlf": False}, "before": None}
            continue
        if info["state"] == "conflict" and info.get("managed") == new_managed:
            # Already what this graph gives (an earlier sync stopped before its record was saved).
            keep[rel] = _sha_text(new_managed)
            adopt[rel] = hashlib.sha256(info["data"]).hexdigest()
            actions.append({"path": rel, "action": "unchanged", "reason": "", "keeps_text": bool(info["mine"].strip())})
            continue
        if info["state"] == "conflict":
            if rel in reset and "managed" in info:
                actions.append({"path": rel, "action": "update", "reason": "reset: your edits above '## My notes' are "
                                "replaced (a copy goes to the backup folder); your notes are kept", "keeps_text": True})
                writes[rel] = {"text": new_managed + info["mine"], "managed": new_managed, "style": info["style"],
                               "before": hashlib.sha256(info["data"]).hexdigest(), "backup": info["data"]}
                continue
            actions.append({"path": rel, "action": "conflict", "reason": info["reason"], "keeps_text": True})
            continue
        has_text = bool(info["mine"].strip())
        if info["managed"] == new_managed:
            keep[rel] = _sha_text(new_managed)
            actions.append({"path": rel, "action": "unchanged", "reason": "", "keeps_text": has_text})
            continue
        actions.append({"path": rel, "action": "update", "reason": "the graph changed; only the managed region is replaced",
                        "keeps_text": has_text})
        writes[rel] = {"text": new_managed + info["mine"], "managed": new_managed, "style": info["style"],
                       "before": hashlib.sha256(info["data"]).hexdigest()}
    counts = {a: sum(1 for row in actions if row["action"] == a) for a in ACTIONS}
    return {"actions": actions, "counts": counts, "graph_sha256": graph["graph_sha256"], "_writes": writes,
            "_record": record, "_drop": drop, "_keep": keep, "_adopt": adopt}


def _replace_file(target, data):
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / ("." + target.name + ".aica-tmp")
    try:
        with open(tmp, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()


def apply_sync(graph, folder, reset=(), backup_dir=None):
    """Sync ``graph`` into the vault ``folder``: write only new notes and unedited managed regions.

    Returns the plan of ``plan_sync`` with ``written`` (paths) and ``skipped`` (paths that changed
    after the plan and were left alone). The vault record is updated last. ``reset`` needs
    ``backup_dir``, a folder outside the vault where the old notes are copied first.
    """
    folder = Path(folder)
    plan = plan_sync(graph, folder, reset)
    record = plan["_record"]
    backups = {rel: item["backup"] for rel, item in plan["_writes"].items() if "backup" in item}
    if backups:
        if backup_dir is None:
            raise NotesError("--reset needs --backup-dir (a folder outside the vault); nothing was written")
        backup = Path(backup_dir).resolve()
        root = folder.resolve()
        if backup == root or root in backup.parents:
            raise NotesError("the backup folder must be outside the vault; nothing was written")
        for rel, data in sorted(backups.items()):
            copy = backup / rel
            if copy.exists():
                raise NotesError(f"backup already exists, not overwritten: {copy}; nothing was written")
        for rel, data in sorted(backups.items()):
            copy = backup / rel
            copy.parent.mkdir(parents=True, exist_ok=True)
            with open(copy, "xb") as handle:
                handle.write(data)
    files_sha = {rel: sha for rel, sha in record["files"].items() if rel not in plan["_drop"]}
    managed_sha = {rel: sha for rel, sha in record.get("managed", {}).items() if rel in files_sha}
    managed_sha.update(plan["_keep"])
    files_sha.update(plan["_adopt"])
    written, skipped = [], []
    for rel, item in sorted(plan["_writes"].items()):
        target = folder / rel
        if item["before"] is None:
            if target.exists():
                skipped.append(rel)
                continue
            data = _encode(item["text"], item["style"])
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                with open(target, "xb") as handle:
                    handle.write(data)
            except FileExistsError:
                skipped.append(rel)
                continue
        else:
            if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != item["before"]:
                skipped.append(rel)
                continue
            data = _encode(item["text"], item["style"])
            _replace_file(target, data)
        files_sha[rel] = hashlib.sha256(data).hexdigest()
        managed_sha[rel] = _sha_text(item["managed"])
        written.append(rel)
    for row in plan["actions"]:
        if row["path"] in skipped:
            row["action"], row["reason"] = "conflict", "the file changed while syncing; it was left alone"
    retired = sorted(r["path"] for r in plan["actions"] if r["action"] == "retired")
    new_record = {"schema": kv.VAULT_SCHEMA, "phase": PHASE_16_3, "graph_sha256": graph["graph_sha256"],
                  "files": files_sha, "managed": {k: v for k, v in managed_sha.items() if k in files_sha},
                  "retired": [r for r in retired if r in files_sha]}
    _replace_file(folder / kv.VAULT_FILE, (json.dumps(new_record, indent=2, sort_keys=True) + "\n").encode("ascii"))
    plan["counts"] = {a: sum(1 for row in plan["actions"] if row["action"] == a) for a in ACTIONS}
    plan["written"], plan["skipped"] = written, skipped
    return plan


def public_plan(plan):
    """The plan without the note texts (safe to print or save)."""
    return {k: v for k, v in plan.items() if not k.startswith("_")}


__all__ = ["NotesError", "split_note", "read_record", "read_vault_notes", "plan_sync", "apply_sync", "public_plan"]
