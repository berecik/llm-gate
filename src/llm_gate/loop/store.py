# SPDX-License-Identifier: AGPL-3.0-or-later
"""The loop's record on disk, and which model may be served.

``<state>/loop/`` (0700):

* ``cycle.json`` — the retrain under way; finished ones go to ``cycles/<id>.json``;
* ``models/<id>/`` — ``files/`` (what the trainer wrote), ``seal.json`` (their digests,
  the machine they belong to, the class of what they were trained on) and
  ``decision.json``;
* ``serving.json`` — the current and the previous model. Replacing this one file is
  the only step that changes what :meth:`Store.resolve` answers;
* ``runs/``, ``work/``, ``logs/``, ``reports/``, ``events.jsonl``, ``children/``.

A model resolves only when its files are the sealed ones, on the machine that
trained it, after a decision to promote it and after it passed the live check. While
the check is still to come, ``serving.json`` says ``unchecked`` and the model before
it is the answer. The one exception: the process that promotes it is alive and holds
``going_live``, because the server must load the model to be checked.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from llm_gate.dataset import private
from llm_gate.paths import state_root

FORMAT = 1
ACTIVE = ("dataset", "training", "evaluating", "decided", "promoting")
FINISHED = ("live", "kept", "would_promote", "skipped", "abandoned")
CACHE_TAG = "Signature: 8a477f597d28d172789f06886806bc55\n# not for backups: see docs/LOOP.md\n"


class StoreError(Exception):
    """The loop's directory cannot be used."""


class Refused(Exception):
    """This model may not be served. ``code`` is one of the report's reasons."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass
class Cycle:
    """One retrain, from the dataset to the decision."""

    id: str
    started: str
    state: str = "dataset"
    reason: str = ""
    nights: int = 0
    failures: int = 0
    dataset: dict[str, Any] = field(default_factory=dict)
    measured: str = ""  # the fingerprint its measurements belong to
    decision: dict[str, Any] = field(default_factory=dict)
    undo: str = ""  # why a promotion is being taken back
    before: dict[str, Any] | None = None  # serving.json before the promotion
    finished: str = ""


def loop_dir() -> Path:
    return state_root() / "loop"


def read_json(path: Path) -> Any:
    """The file's content; None when it is not there or cannot be read."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_json(path: Path, data: Any) -> None:
    """In one step and on the disk: after a power cut it is the old or the new one."""
    tmp = path.with_name(f".{path.name}.tmp")
    with private.open_file(tmp) as f:
        f.write((json.dumps(data, indent=1) + "\n").encode())
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


MACHINE_IDS = (Path("/etc/machine-id"), Path("/var/lib/dbus/machine-id"))
CONTAINER = (Path("/.dockerenv"), Path("/run/.containerenv"))  # the id is the image's


def _hashed_id(raw: str) -> str:
    return hashlib.sha256(f"llm-gate-loop:{raw}".encode()).hexdigest()[:32]


def machine_id() -> str:
    """A hash that is the same after a reboot and another on every other machine;
    ``""`` when this system has no machine id of its own (none, an empty or a filler
    one, or a container, whose id comes with the image)."""
    raw = ""
    if any(p.exists() for p in CONTAINER):
        return ""
    for p in MACHINE_IDS:
        try:
            found = p.read_text(encoding="ascii").strip()
        except (OSError, ValueError):
            continue
        if not raw and re.fullmatch(r"[0-9a-f]{32}", found) and len(set(found)) > 1:
            raw = found
    if not raw and sys.platform == "darwin":
        argv = ["/usr/sbin/ioreg", "-rd1", "-c", "IOPlatformExpertDevice"]
        try:
            out = subprocess.run(argv, capture_output=True, text=True, timeout=10, check=False)
        except (OSError, subprocess.SubprocessError):
            return ""
        raw = next((x for x in out.stdout.splitlines() if "IOPlatformUUID" in x), "")
    return _hashed_id(raw) if raw else ""


def in_git(path: Path) -> bool:
    p = Path(os.path.realpath(path))
    return any((x / ".git").exists() for x in (p, *p.parents))


def process_start(pid: int) -> str:
    """Something that tells this process from a later one with the same number;
    ``""`` when there is no such process."""
    stat = Path(f"/proc/{pid}/stat")
    if Path("/proc/self/stat").exists():
        try:
            fields = stat.read_text(encoding="utf-8", errors="replace").rpartition(")")[2].split()
        except OSError:
            return ""
        return "" if fields[0] == "Z" else fields[19]
    argv = ["ps", "-o", "lstart=", "-p", str(pid)]
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip()


class Store:
    def __init__(self, root: Path | None = None, machine: str | None = None) -> None:
        self.root = root or loop_dir()
        self.machine = machine_id() if machine is None else machine
        self.synced: tuple[Path, ...] = ()
        self._known: dict[str, Any] | None = None  # digests that health remembers

    def configure(self, machine: str, synced: tuple[Path, ...]) -> Store:
        """The site's settings: ``loop.machine_id``, which counts only on a system
        without an id of its own, and ``synced_paths``."""
        if machine and not self.machine:
            self.machine = _hashed_id(f"configured:{machine}")
        self.synced = synced
        return self

    # -- the directory -------------------------------------------------------------------
    def misplaced(self, synced: tuple[Path, ...] = ()) -> str:
        """Why private models must not lie here; ``""`` = they may."""
        real = Path(os.path.realpath(self.root))
        if in_git(real):
            return "in_git"
        for p in synced:
            s = Path(os.path.realpath(p))
            if s == real or s in real.parents or real in s.parents:
                return "synced"
        return ""

    def prepare(self, synced: tuple[Path, ...] = ()) -> None:
        self.synced = synced
        if why := self.misplaced(synced):
            raise StoreError(
                "the loop's directory is inside a git repository"
                if why == "in_git"
                else "the loop's directory is in, or holds, a folder of synced_paths"
            )
        for d in ("", "cycles", "models", "runs", "work", "logs", "reports", "children"):
            private.make_dir(self.root / d)
        for d in ("models", "work", "runs"):
            tag = self.root / d / "CACHEDIR.TAG"  # tar, borg and restic can leave these out
            if not tag.exists():
                private.write_text(tag, CACHE_TAG)

    @contextmanager
    def lock(self) -> Iterator[bool]:
        """False when another run has it."""
        with private.open_file(self.root / "lock") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
            yield True

    # -- processes of a run that was killed ------------------------------------------------
    def adopt(self, pid: int, what: str) -> Path:
        path = self.root / "children" / f"{pid}.json"
        write_json(path, {"pid": pid, "what": what, "start": process_start(pid)})
        return path

    def orphans(self) -> list[str]:
        """What an earlier run started and is still going; forgets the others."""
        out = []
        for p in sorted((self.root / "children").glob("*.json")):
            d = read_json(p) or {}
            if d.get("start") and process_start(int(d["pid"])) == d["start"]:
                out.append(str(d["what"]))
            else:
                p.unlink(missing_ok=True)
        return out

    # -- cycles --------------------------------------------------------------------------
    def cycle(self) -> Cycle | None:
        d = read_json(self.root / "cycle.json")
        if d is None and (self.root / "cycle.json").exists():
            raise StoreError("cycle.json cannot be read")
        if not d:
            return None
        # Cut off while it was finished: the record in cycles/ counts, unless a
        # person promotes a model that waited.
        done = read_json(self.root / "cycles" / f"{d['id']}.json")
        if done and (done["state"], d["state"]) != ("would_promote", "promoting"):
            return None
        return Cycle(**d)

    def save(self, c: Cycle) -> None:
        write_json(self.root / "cycle.json", asdict(c))

    def finish(self, c: Cycle, state: str, reason: str, now: datetime) -> None:
        assert state in FINISHED
        c.state, c.reason, c.finished = state, reason, now.isoformat(timespec="seconds")
        write_json(self.root / "cycles" / f"{c.id}.json", asdict(c))
        (self.root / "cycle.json").unlink(missing_ok=True)
        shutil.rmtree(self.work(c.id), ignore_errors=True)

    def finished(self) -> list[Cycle]:
        """Oldest first."""
        found = [read_json(p) for p in (self.root / "cycles").glob("*.json")]
        return sorted((Cycle(**d) for d in found if d), key=lambda c: (c.started, c.id))

    def new_cycle(self, now: datetime) -> Cycle:
        base = f"{now:%Y%m%d}"
        cid, n = base, 1
        while (self.root / "cycles" / f"{cid}.json").exists() or self.model(cid).exists():
            n += 1
            cid = f"{base}-{n}"
        c = Cycle(cid, now.isoformat(timespec="seconds"))
        self.save(c)
        return c

    def work(self, cid: str) -> Path:
        return self.root / "work" / cid

    # -- models --------------------------------------------------------------------------
    def model(self, cid: str) -> Path:
        return self.root / "models" / cid

    def seal(self, c: Cycle, artifact: str, base: str, now: datetime) -> None:
        """Record exactly what the trainer wrote. ``artifact`` must be a file or
        folder in ``files/``."""
        if not self.machine:
            raise Refused("no_machine_id")
        files = self._in_place(c.id)
        root = Path(os.path.realpath(files))
        try:
            at = Path(os.path.realpath(files / artifact))
            found = bool(artifact) and at.exists() and (at == root or root in at.parents)
        except ValueError:  # not a path at all
            found = False
        if not found:
            raise Refused("no_artifact")
        digests = self._digests(files)
        if not digests:
            raise Refused("no_artifact")
        for p in (files.parent, files, *files.rglob("*")):
            private.tighten(p)
        seal = {
            "format": FORMAT,
            "id": c.id,
            "created": now.isoformat(timespec="seconds"),
            "machine": self.machine,
            "class": c.dataset.get("class", "private"),
            "dataset": c.dataset.get("name", ""),
            "base": base[:200],
            "artifact": str(at.relative_to(root)),
            "files": digests,
        }
        write_json(self.model(c.id) / "seal.json", seal)

    def record_decision(self, cid: str, verdict: str, numbers: Mapping[str, Any]) -> None:
        d = {
            "id": cid,
            "verdict": verdict,
            "seal": sha256(self.model(cid) / "seal.json"),
            "generation": self.serving()["generation"],  # what it was compared with
            "numbers": dict(numbers),
        }
        write_json(self.model(cid) / "decision.json", d)

    def compared_with_current(self, cid: str) -> bool:
        d = read_json(self.model(cid) / "decision.json") or {}
        return bool(d.get("generation") == self.serving()["generation"])

    def _in_place(self, cid: str) -> Path:
        """The ``files`` folder of ``cid``, which really lies in this directory, and
        this directory where private models may lie."""
        files = self.model(cid) / "files"
        if any(p.is_symlink() for p in (self.root / "models", files.parent, files)):
            raise Refused("link_in_files")
        if self.misplaced(self.synced):
            raise Refused("misplaced")
        return files

    def _own(self, cid: str) -> None:
        """Nobody else can change, or swap, what is checked here."""
        for p in (self.root, self.root / "models", self.model(cid), self.model(cid) / "files"):
            s = p.stat()
            if s.st_uid != os.geteuid() or s.st_mode & 0o077:
                raise Refused("open_directory")

    def artifact(self, cid: str, *, quick: bool = False) -> Path:
        """The sealed artifact of ``cid``, its files checked; :class:`Refused`
        when they, or the machine, are others. ``quick``: only the names and sizes,
        for a status line; never to decide what is loaded."""
        d = self.model(cid)
        seal = read_json(d / "seal.json")
        if not isinstance(seal, dict) or seal.get("id") != cid:
            raise Refused("no_seal")
        if not self.machine or seal.get("machine") != self.machine:
            raise Refused("other_machine")
        files = self._in_place(cid)
        try:
            self._own(cid)
            found, sealed = self._digests(files, quick), dict(seal["files"])
            if quick:
                sealed = {k: {"size": v["size"]} for k, v in sealed.items()}
            if found != sealed:
                raise Refused("changed_files")
            return Path(os.path.realpath(files)) / str(seal["artifact"])
        except (OSError, LookupError, TypeError, AttributeError):
            raise Refused("changed_files") from None

    def promotable(self, cid: str, *, quick: bool = False) -> Path:
        """:meth:`artifact`, when it was decided to promote exactly these files."""
        path = self.artifact(cid, quick=quick)
        d = read_json(self.model(cid) / "decision.json")
        if not isinstance(d, dict) or d.get("verdict") != "promote":
            raise Refused("not_decided")
        if d.get("id") != cid or d.get("seal") != sha256(self.model(cid) / "seal.json"):
            raise Refused("not_decided")
        return path

    def model_class(self, cid: str) -> str:
        return str((read_json(self.model(cid) / "seal.json") or {}).get("class") or "private")

    # -- what is served --------------------------------------------------------------------
    def serving(self) -> dict[str, Any]:
        """``current`` and ``previous`` (model ids, or None for the base model) and
        ``generation``, which grows with every change. ``unchecked``: ``current`` has
        not passed its live check. ``rollback_pending``: the rollback command has not
        succeeded yet."""
        d = read_json(self.root / "serving.json")
        if not isinstance(d, dict):
            return {"current": None, "previous": None, "generation": 0}
        return d

    def serve(self, current: str | None, previous: str | None, mark: str = "") -> None:
        """``mark``: ``unchecked`` or ``rollback_pending``, until :meth:`settled`."""
        d = {
            "current": current,
            "previous": previous,
            "generation": int(self.serving()["generation"]) + 1,
        }
        write_json(self.root / "serving.json", d | ({mark: True} if mark else {}))

    def settled(self) -> None:
        """The live check was passed, or the rollback command succeeded."""
        d = {k: v for k, v in self.serving().items() if k not in ("unchecked", "rollback_pending")}
        write_json(self.root / "serving.json", d)

    def restore(self, before: Mapping[str, Any]) -> None:
        """Take a promotion back: nothing has changed since ``before``."""
        write_json(self.root / "serving.json", dict(before))

    @contextmanager
    def going_live(self) -> Iterator[None]:
        """While this process lives and is in the block, :meth:`resolve` gives the
        model under promotion. The kernel ends it with the process."""
        with private.open_file(self.root / "going_live") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            yield

    def _is_going_live(self) -> bool:
        try:
            fd = os.open(self.root / "going_live", os.O_RDONLY)
        except OSError:
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        finally:
            os.close(fd)
        return False

    def in_use(self) -> str | None:
        """The id of the model :meth:`resolve` is about; None = the base model."""
        s = self.serving()
        if s.get("unchecked") and not self._is_going_live():
            s = self.serving()  # it may have passed the check this moment
            if s.get("unchecked"):
                return str(s["previous"]) if s["previous"] else None
        return str(s["current"]) if s["current"] else None

    def resolve(self, *, quick: bool = False) -> Path | None:
        """The artifact the site's server may load now; None = the base model."""
        path = self.root / "serving.json"
        if path.exists() and read_json(path) is None:
            raise Refused("no_record")
        cid = self.in_use()
        return self.promotable(cid, quick=quick) if cid else None

    def resolve_again(self) -> Path | None:
        """:meth:`resolve` for a check that runs often: a file is read again only when
        its size, times or inode changed since it was last read."""
        at = self.root / "digests.json"
        known = read_json(at)
        self._known = dict(known) if isinstance(known, dict) else {}
        before = dict(self._known)
        try:
            return self.resolve()
        finally:
            if self._known != before:
                try:
                    write_json(at, self._known)
                except OSError:
                    pass  # two checks at once: read again next time
            self._known = None

    def waiting(self) -> list[str]:
        """The models that "would promote" and still can be."""
        return [
            c.id
            for c in self.finished()
            if c.state == "would_promote" and self.compared_with_current(c.id)
        ]

    def prune(self, keep: int) -> None:
        """Delete the models that are neither served, nor the way back, nor under
        way, nor waiting for a person, nor among the ``keep`` newest others."""
        s, c = self.serving(), self.cycle()
        fixed = {s["current"], s["previous"], c.id if c else None, *self.waiting()}
        if c and c.before:
            fixed |= {c.before.get("current"), c.before.get("previous")}
        models = [p for p in (self.root / "models").iterdir() if p.is_dir()]
        others = sorted((p for p in models if p.name not in fixed), key=lambda p: p.name)
        for p in others[: max(0, len(others) - keep)]:
            shutil.rmtree(p, ignore_errors=True)
        for p in (self.root / "work").iterdir():
            if p.is_dir() and (c is None or p.name != c.id):
                shutil.rmtree(p, ignore_errors=True)

    def _digests(self, files: Path, quick: bool = False) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for p in sorted(files.rglob("*")):
            if p.is_symlink():
                raise Refused("link_in_files")  # what it points to is not sealed
            if p.is_file():
                size = {"size": p.stat().st_size}
                out[str(p.relative_to(files))] = size if quick else {"sha256": self._sha(p), **size}
        return out

    def _sha(self, p: Path) -> str:
        if self._known is None:
            return sha256(p)
        s = p.stat()
        # A program can set the other times back, but not ctime.
        now = [s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino, s.st_dev]
        key = str(p.relative_to(self.root))
        if not isinstance(old := self._known.get(key), list) or old[:-1] != now:
            self._known[key] = old = [*now, sha256(p)]
        return str(old[-1])
