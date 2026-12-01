"""Atomic completed-turn snapshots; OS locks release automatically after a crash."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class TurnCheckpoint:
    def __init__(self, path, identity, resume=False):
        self.path = Path(path)
        self.identity = identity
        self.resume = resume
        self.document = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = self.path.with_suffix(".lock").open("a+b")
        self.lock.seek(0)
        if os.name == "nt":
            import msvcrt
            if os.fstat(self.lock.fileno()).st_size == 0:
                self.lock.write(b"0")
                self.lock.flush()
            self.lock.seek(0)
            try:
                msvcrt.locking(self.lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                self.lock.close()
                raise RuntimeError("Run is already locked by another process")
        else:
            import fcntl
            try:
                fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                self.lock.close()
                raise RuntimeError("Run is already locked by another process")
        return self

    def __exit__(self, *args):
        self.lock.close()

    def start(self, initial_state, memory):
        if self.resume:
            doc = json.loads(self.path.read_text(encoding="utf-8"))
            checksum = doc.pop("checksum")
            if fingerprint(doc) != checksum:
                raise ValueError("Checkpoint checksum mismatch")
            if doc["version"] != 1 or doc["identity"] != self.identity:
                raise ValueError("Checkpoint experiment fingerprint mismatch")
            self.document = doc
            memory.restore_checkpoint_snapshot(doc["memory"])
        else:
            if self.path.exists():
                raise FileExistsError("Checkpoint already exists; use explicit resume")
            self.document = {"version": 1, "identity": self.identity,
                             "state": initial_state, "next_problem_index": 0,
                             "completed_turns": [], "incomplete_turn": None,
                             "memory": memory._build_bundle_dict()}
            self._save()
        return self.document

    def _save(self):
        doc = self.document
        atomic_json(self.path, {**doc, "checksum": fingerprint(doc)})

    def begin(self, turn_id, problem_id):
        if self.document.get("incomplete_turn"):
            self.document.setdefault("interrupted_attempts", []).append(dict(self.document["incomplete_turn"]))
        self.document["incomplete_turn"] = {"turn_id": turn_id, "problem_id": problem_id}
        self._save()

    def commit(self, state, records, memory, problem_count):
        # Serialize immediately; no shared mutable memory references survive the commit.
        self.document = json.loads(json.dumps({
            **self.document, "state": state, "next_problem_index": state["turn_id"] % problem_count,
            "completed_turns": records, "memory": memory._build_bundle_dict(), "incomplete_turn": None,
        }))
        self._save()

    def record_candidate(self, attempt):
        pending = self.document["incomplete_turn"]
        history = pending.setdefault("candidates", [])
        if history and history[-1]["candidate_number"] == attempt["candidate_number"]:
            history[-1] = attempt
        else:
            history.append(attempt)
        self._save()

    def record_repair(self, proposal):
        pending = self.document["incomplete_turn"]
        history = pending.setdefault("repair_proposals", [])
        if history and history[-1]["proposal_number"] == proposal["proposal_number"]:
            history[-1] = proposal
        else:
            history.append(proposal)
        self._save()
