# SPDX-License-Identifier: AGPL-3.0-or-later
"""System-state snapshots for the RAG ``system`` source (``collect: system``).

Writes short, redacted Markdown files under ``<rag>/system/`` so any client can
answer "what is going on with this machine?" from facts: failed units, the
units you name (``units:``), journal error summary, k3s pods, disks, GPUs and
the latest reports of your night jobs (``report_dirs:``). Every command is
best-effort with a timeout; a missing tool just leaves its section out. The
section headings are Polish, like the rest of the shipped phrases; the
snapshot is indexed text, not shown verbatim.

Source attributes (``rag.yaml``, on the ``system`` source):

* ``units`` — ``systemctl --user`` unit patterns to list, e.g. ``["myapp*"]``;
* ``report_dirs`` — directories whose newest report is included: a path
  (newest ``*.md``) or ``{path: ..., pattern: "*report*", title: ...}``, where
  ``path`` may also be a list (the newest file across all of them, e.g. a
  tool that writes to ``/var/log/x`` or ``/var/lib/x``) and ``title`` replaces
  the section heading ``Ostatni raport: <name>``;
* ``private_dirs`` — report directories below any of these are never
  included (they hold private material, e.g. a voice assistant's learning
  reports). An entry with a glob character (``*?[``) is a pattern matched
  against the report directory and each of its parents, e.g.
  ``"*/assistant/*/learning"``;
* ``title`` — the heading prefix (default ``Stan systemu``).
"""

from __future__ import annotations

import fnmatch
import os
import re
import shutil
import subprocess
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from llm_gate.knowledge.secrets import redact

_TS = re.compile(r"^\S+\s+\S+\s+\S+\s+")  # "Dec 22 10:00:01 host" prefix → dropped
_NUM = re.compile(r"\b\d+\b")


def _run(cmd: list[str], timeout: float = 20.0) -> str:
    exe = shutil.which(cmd[0])
    if not exe:
        return ""
    try:
        out = subprocess.run(
            [exe, *cmd[1:]], capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return (out.stdout or "").strip()


def _section(title: str, body: str, limit: int = 6000) -> str:
    body = body.strip()
    if not body:
        return ""
    if len(body) > limit:
        body = body[:limit] + "\n…"
    return f"## {title}\n\n```\n{body}\n```\n"


def journal_summary(text: str, top: int = 40) -> str:
    """Journal lines → unique messages (numbers masked) with counts."""
    c: Counter[str] = Counter()
    for ln in text.splitlines():
        msg = _TS.sub("", ln).strip()
        if msg:
            c[_NUM.sub("N", msg)[:200]] += 1
    return "\n".join(f"{n:5d}× {m}" for m, n in c.most_common(top))


def _latest(dirs: list[Path], pattern: str, limit: int = 4000) -> str:
    files: list[Path] = []
    for d in dirs:
        if d.is_dir():
            files.extend(d.glob(pattern))
    if not files:
        return ""
    newest = max(files, key=lambda p: p.stat().st_mtime)
    try:
        return f"{newest}\n\n" + newest.read_text(encoding="utf-8", errors="replace")[:limit]
    except OSError:
        return ""


_GLOB = re.compile(r"[*?\[]")


def _private_dir(d: Path, private: Sequence[Path | str]) -> bool:
    """A report directory inside one of ``private`` — never part of a shareable
    snapshot. A glob entry matches the directory or any of its parents."""
    r = d.expanduser().resolve()
    for p in private:
        raw = os.path.expanduser(str(p))
        if _GLOB.search(raw):
            if any(fnmatch.fnmatchcase(str(x), raw) for x in (r, *r.parents)):
                return True
            continue
        pr = Path(raw).resolve()
        if r == pr or pr in r.parents:
            return True
    return False


@dataclass(frozen=True)
class ReportSpec:
    """One ``report_dirs`` entry: where to look, for what, under which heading."""

    dirs: tuple[Path, ...]
    pattern: str = "*.md"
    title: str = ""

    @property
    def heading(self) -> str:
        return self.title or f"Ostatni raport: {self.dirs[0].name}"


def report_specs(items: Sequence[Any]) -> list[ReportSpec]:
    """``report_dirs`` entries → :class:`ReportSpec` (entries without a path are
    dropped)."""
    out: list[ReportSpec] = []
    for it in items or ():
        if isinstance(it, Mapping):
            raw = it.get("path")
            paths = raw if isinstance(raw, list | tuple) else [raw]
            dirs = tuple(Path(str(x)).expanduser() for x in paths if x)
            if dirs:
                out.append(
                    ReportSpec(dirs, str(it.get("pattern") or "*.md"), str(it.get("title") or ""))
                )
        elif it:
            out.append(ReportSpec((Path(str(it)).expanduser(),)))
    return out


def collect(
    out_dir: Path,
    *,
    now: datetime | None = None,
    report_dirs: Sequence[Any] | None = None,
    units: Sequence[str] = (),
    private_dirs: Sequence[Path | str] = (),
    title: str = "Stan systemu",
) -> list[Path]:
    """Write the snapshot files; returns what was written."""
    now = now or datetime.now()
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = now.strftime("%Y-%m-%d %H:%M")
    docs: dict[str, str] = {}

    units = "\n".join(
        filter(
            None,
            [
                _section(
                    "Nieudane usługi systemowe (systemctl --failed)",
                    _run(["systemctl", "--failed", "--no-legend", "--plain"]) or "brak",
                ),
                _section(
                    "Nieudane usługi użytkownika (systemctl --user --failed)",
                    _run(["systemctl", "--user", "--failed", "--no-legend", "--plain"]) or "brak",
                ),
                _section(
                    f"Usługi ({' '.join(units)})",
                    _run(
                        [
                            "systemctl",
                            "--user",
                            "list-units",
                            *units,
                            "--all",
                            "--no-legend",
                            "--plain",
                        ]
                    ),
                )
                if units
                else "",
                _section("Timery", _run(["systemctl", "list-timers", "--all", "--no-legend"])),
            ],
        )
    )
    docs["services.md"] = units

    jr = _run(
        ["journalctl", "-p", "err", "--since", "-24h", "--no-pager", "-o", "short", "-q"],
        timeout=40,
    )
    jr_user = _run(
        [
            "journalctl",
            "--user",
            "-p",
            "warning",
            "--since",
            "-24h",
            "--no-pager",
            "-o",
            "short",
            "-q",
        ],
        timeout=40,
    )
    docs["journal.md"] = "\n".join(
        filter(
            None,
            [
                _section("Błędy systemu z ostatnich 24 h (zliczone)", journal_summary(jr)),
                _section(
                    "Ostrzeżenia usług użytkownika z ostatnich 24 h (zliczone)",
                    journal_summary(jr_user),
                ),
            ],
        )
    )

    docs["hardware.md"] = "\n".join(
        filter(
            None,
            [
                _section(
                    "Dyski (df -h)",
                    _run(["df", "-h", "-x", "tmpfs", "-x", "devtmpfs", "-x", "efivarfs"]),
                ),
                _section("Pamięć (free -h)", _run(["free", "-h"])),
                _section(
                    "GPU NVIDIA (nvidia-smi)",
                    _run(
                        [
                            "nvidia-smi",
                            (
                                "--query-gpu=name,utilization.gpu,memory.used,memory.total,"
                                "temperature.gpu"
                            ),
                            "--format=csv",
                        ]
                    ),
                ),
                _section("Obciążenie (uptime)", _run(["uptime"])),
                _section("Kernel", _run(["uname", "-r"])),
            ],
        )
    )

    docs["k3s.md"] = _section(
        "Pody k3s (kubectl get pods -A)", _run(["kubectl", "get", "pods", "-A", "-o", "wide"])
    )

    # Reports under a private directory are left out: they belong to a
    # private source.
    specs = [
        spec
        for spec in report_specs(list(report_dirs or []))
        if not any(_private_dir(d, private_dirs) for d in spec.dirs)
    ]
    docs["reports.md"] = "\n".join(
        filter(
            None, [_section(spec.heading, _latest(list(spec.dirs), spec.pattern)) for spec in specs]
        )
    )

    written: list[Path] = []
    for name, body in docs.items():
        if not body.strip():
            continue
        p = out_dir / name
        p.write_text(f"# {title} — {name[:-3]} ({stamp})\n\n" + redact(body), encoding="utf-8")
        written.append(p)
    return written


__all__ = ["ReportSpec", "collect", "journal_summary", "report_specs"]
