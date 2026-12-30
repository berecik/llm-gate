# SPDX-License-Identifier: AGPL-3.0-or-later
"""``.llm-gate/generators.yaml``: the commands that own folders of a project, and
``llm-gate generators``, with which the person says yes or no to each (docs/LADDER.md §13).

The file is the project's, so it approves nothing. A yes is kept in llm-gate's own state on this
machine, for this repository, this entry and this content of its scripts: a ladder works on what
earlier runs merged, and one of those may have changed a script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, TextIO

from llm_gate import paths
from llm_gate.agent import contained, owned, plainyaml, setup_env, setup_run
from llm_gate.agent.headless import SetupError
from llm_gate.agent.permissions import Policy
from llm_gate.agent.reviewrules import tracked_text
from llm_gate.agent.settings import Settings, user_permissions_file
from llm_gate.agent.setup_run import SetupConfig
from llm_gate.agent.spec import SpecError
from llm_gate.agent.webtext import one_line, printable, visible
from llm_gate.agent.words import row_of
from llm_gate.agent.workspace import WorkspaceError, find_root, git, is_repo, snapshot

GENERATORS_FILE = ".llm-gate/generators.yaml"
#: What a stored word has.
_WORD = frozenset({"digest", "approved", "when", "pass_env", "entry", "inputs", "scripts"})


@dataclass(frozen=True)
class LadderGenerator:
    """An entry of the file. ``inputs``: globs of what it reads; ``()`` = not said. ``scratch``:
    folders for its build output, which git ignores. Both are no field of
    :class:`.TreeGenerator`, whose stored words are compared field by field."""

    gen: owned.TreeGenerator
    inputs: tuple[str, ...] = ()
    scratch: tuple[str, ...] = ()

    @property
    def scripts(self) -> list[str]:
        """The files that its command and its check start."""
        found = [owned.script_of(s.command) for s in self.gen.steps()]
        return list(dict.fromkeys(f for f in found if f))


# -- the file --------------------------------------------------------------------------------


def load(project: Path, tree: str) -> list[LadderGenerator]:
    """The entries of the file in ``tree``; ``[]`` = there is no such file."""
    text = tracked_text(project, project, tree, GENERATORS_FILE)
    return [] if text is None else parse(text)


def parse(text: str) -> list[LadderGenerator]:
    """:class:`SetupError` for a file that cannot be meant."""
    try:
        data = plainyaml.load(text)
        data = {} if data is None else data
        if not isinstance(data, dict) or set(data) - {"generators"}:
            raise SpecError("a mapping with the key generators, and no other, is needed")
        rows = data.get("generators") or []
        if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
            raise SpecError("generators must be a list of entries")
        inputs = [_inputs(r, f"generators[{n}]") for n, r in enumerate(rows, 1)]
        scratch = [_scratch(r, f"generators[{n}]") for n, r in enumerate(rows, 1)]
        entries = [{k: v for k, v in r.items() if k not in ("inputs", "scratch")} for r in rows]
        gens = owned.parse([{**r, "when": "after_build"} for r in entries])
    except (plainyaml.PlainYamlError, SpecError) as exc:
        raise SetupError(f"{GENERATORS_FILE}: {exc}") from exc
    return [LadderGenerator(*x) for x in zip(gens, inputs, scratch, strict=True)]


def _inputs(row: Mapping[Any, Any], at: str) -> tuple[str, ...]:
    if "when" in row:
        raise SpecError(f"{at}: `when` is not for this file: a ladder runs it after a round")
    said = row.get("inputs")
    said = [] if said is None else said
    if not isinstance(said, list) or not all(isinstance(x, str) and x.strip() for x in said):
        raise SpecError(f"{at}.inputs must be a list of path globs")
    for x in said:  # these would silently match nothing
        if x.strip()[0] in "/~!" or ".." in x.strip().split("/"):
            raise SpecError(f"{at}.inputs: {x!r} is not a path inside the project")
        if not x.isprintable() or visible(x) != x:
            raise SpecError(f"{at}.inputs must have printable, visible characters only")
    return tuple(dict.fromkeys(x.strip() for x in said))


def _scratch(row: Mapping[Any, Any], at: str) -> tuple[str, ...]:
    said = row.get("scratch")
    said = [] if said is None else [said] if isinstance(said, str) else said
    if not isinstance(said, list) or not all(isinstance(x, str) for x in said):
        raise SpecError(f"{at}.scratch must be a list of folders")
    return tuple(dict.fromkeys(owned._folder(x, f"{at}.scratch") for x in said))


def problems(
    project: Path,
    tracked: owned.Tracked,
    entries: Sequence[LadderGenerator],
    rules: Policy | None = None,
) -> list[tuple[str, str]]:
    """(id, why) for each entry that no run could use, by its files and by what is there now.
    ``rules``: those of the project, for places that they close."""
    out: list[tuple[str, str]] = []
    for n, e in enumerate(entries):
        g = e.gen

        def bad(why: str, gid: str = g.id) -> None:
            out.append((gid, why))

        for step in g.steps():
            if why := owned.agents_code(step, {}) or tracked.missing(step):
                bad(f"`{step.command}` {why}")
        if not g.everything:
            bad("it owns nothing: name the folders or files that the command writes")
        for o in g.everything:
            for other in entries:
                if ran := next((s for s in other.scripts if owned.within(s, o)), ""):
                    whose = "its" if other is e else f"the generator {other.gen.id}'s"
                    bad(f"it owns {o}, and {whose} command runs {ran}")
            for other in entries[:n]:
                if any(owned.overlap(o, x) for x in other.gen.everything):
                    bad(f"{o} belongs to the generator {other.gen.id} already")
        for o in g.owns:
            if why := owned.place_problem(project, o, rules):
                bad(f"{o} {why}")
        for f in g.owns_files:
            if why := owned.file_problem(project, f, rules):
                bad(f"{f} {why}")
        # In no tree, so the next task would not have it.
        for o, probe in (*((o, f"{o}/x") for o in g.owns), *((f, f) for f in g.owns_files)):
            args = ("check-ignore", "-q", "--no-index", "--", probe)
            if git(project, *args, check=False).returncode == 0:
                bad(
                    f"{o}: git ignores it, so what is generated there would not reach the next task"
                    " (a folder that only holds build output goes under `scratch`)"
                )
        for s in e.scratch:
            taken = [
                (o, x.gen.id) for x in entries for o in x.gen.everything if owned.overlap(s, o)
            ]
            args = ("check-ignore", "-q", "--no-index", "--", f"{s}/x")
            why = owned.scratch_problem(project, s, rules)
            if not why and taken:
                why = f"overlaps {taken[0][0]}, and {taken[0][0]} belongs to the generator {taken[0][1]}"
            if not why and any(owned.within(n, s) for n in (*tracked.files, *tracked.links)):
                why = "cannot be scratch: git tracks files in it"
            if not why and git(project, *args, check=False).returncode != 0:
                why = "cannot be scratch: git does not ignore it, so it would be part of a change"
            if why:
                bad(f"{s} {why}")
    return list(dict.fromkeys(out))


# -- the person's word -----------------------------------------------------------------------


def _file() -> Path:
    return paths.state_root() / "agent" / "generator-words.json"


def _all_words() -> dict[str, dict[str, Any]]:
    """main checkout → its mark and its words. A file that cannot be read is an error: taken for
    an empty one, the next word would write over all others."""
    file = _file()
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
        for v in data.values():
            rows = v["words"].values()
            if not (isinstance(v["mark"], str) and all(set(r) >= _WORD for r in rows)):
                raise ValueError("it has another form")
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, AttributeError, TypeError, KeyError) as exc:
        raise SetupError(f"{file} cannot be read: {exc}") from exc
    return dict(data)


def _place(project: Path) -> tuple[Path, Path] | None:
    """The main checkout, and the file of our own with its mark (see :mod:`.contained`; that one's
    mark is made anew with each of its words)."""
    at = contained._place(project)
    return (at[0], at[1].with_name("generators")) if at else None


def _known(project: Path) -> dict[str, Any] | None:
    """The mark and the words of this very repository, not of another one at the same path."""
    if (at := _place(project)) is None:
        return None
    try:
        mark = at[1].read_text(encoding="utf-8").strip() if not at[1].is_symlink() else ""
    except (OSError, ValueError):
        return None
    row = _all_words().get(str(at[0]))
    return row if row and mark and row["mark"] == mark else None


def _said(project: Path) -> dict[str, dict[str, Any]]:
    known = _known(project)
    return known["words"] if known else {}


def _keep(project: Path, gid: str, row: dict[str, Any]) -> None:
    if (at := _place(project)) is None:
        raise SetupError(f"{project} has no git repository of its own")
    main_checkout, note = at
    known, data = _known(project), _all_words()
    if known is None:  # a mark that lay there may have come with an archive
        known = {"mark": secrets.token_hex(16), "words": {}}
        note.parent.mkdir(parents=True, exist_ok=True)
        note.unlink(missing_ok=True)
        note.write_text(known["mark"] + "\n", encoding="utf-8")
    data[str(main_checkout)] = {**known, "words": {**known["words"], gid: row}}
    file = _file()
    file.parent.mkdir(parents=True, exist_ok=True)
    part = file.with_name(f"{file.name}.{secrets.token_hex(4)}")
    part.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    part.replace(file)


def _content(e: LadderGenerator, tracked: owned.Tracked) -> dict[str, Any]:
    """All that a word is about: the entry, ``inputs``, ``scratch``, and mode and blob of each
    script. Without ``scratch`` there is no such key: words from before it still count."""
    scripts = {f: list(tracked.files.get(f) or ()) for f in e.scripts}
    more = {"scratch": list(e.scratch)} if e.scratch else {}
    return {"entry": row_of(e.gen), "inputs": list(e.inputs), "scripts": scripts, **more}


def digest(content: Mapping[str, Any]) -> str:
    said = json.dumps(content, sort_keys=True)
    return hashlib.sha256(said.encode("utf-8", "surrogatepass")).hexdigest()


def _changed(old: Mapping[str, Any], new: Mapping[str, Any]) -> str:
    """What is another one now, in words."""
    was, now = old["entry"], new["entry"]
    out = [k for k in now if was.get(k) != now[k]]
    out += ["inputs"] if old["inputs"] != new["inputs"] else []
    out += ["scratch"] if old.get("scratch") != new.get("scratch") else []
    for f, had in old["scripts"].items():
        out += [f"the script {f}"] if f in new["scripts"] and new["scripts"][f] != had else []
    return ", ".join(out) or "what it starts"


def _setup() -> SetupConfig:
    raw = Settings.from_config().raw.get("new") or {}
    return SetupConfig.from_config(raw.get("setup"))


def _gets(g: owned.TreeGenerator, cfg: SetupConfig) -> list[str]:
    """The variables that it may get: all that the setting names, since the shell of a later run
    may have more of them than the one in which the person says yes."""
    return list(cfg.pass_env) if g.passed and cfg.sandbox else []


def days(project: Path) -> dict[str, str]:
    """id → the day of the last word on it."""
    return {gid: str(row["when"]) for gid, row in _said(project).items()}


def standing(
    project: Path, tree: str, cfg: SetupConfig | None = None
) -> list[tuple[LadderGenerator, str, str]]:
    """What the person said to each entry of the file in ``tree``: ``yes``, ``no``, ``none`` =
    nothing, ``changed`` = to something else, and then what is new. :class:`SetupError` when the
    file, or an entry of it, cannot be used. ``cfg``: ``new.setup`` of the run."""
    if not (entries := load(project, tree)):
        return []
    tracked = owned.Tracked(project, tree)
    if wrong := problems(project, tracked, entries):
        raise SetupError(f"{GENERATORS_FILE}: " + "; ".join(f"{i}: {why}" for i, why in wrong))
    return words(project, tracked, entries, cfg or _setup())


def words(
    project: Path, tracked: owned.Tracked, entries: Sequence[LadderGenerator], cfg: SetupConfig
) -> list[tuple[LadderGenerator, str, str]]:
    """:func:`standing` of entries that were read already."""
    stored = _said(project)
    out = []
    for e in entries:
        now, row = _content(e, tracked), stored.get(e.gen.id)
        word, what = "none", ""
        if row is not None and row["digest"] != digest(now):
            word, what = "changed", _changed(row, now)
        elif row is not None:
            word = "yes" if row["approved"] is True else "no"
            more = setup_env.added(_gets(e.gen, cfg), row["pass_env"])
            if word == "yes" and more:
                word, what = "changed", f"it would get the variable {', '.join(more)}, too"
        out.append((e, word, what))
    return out


# -- for the person -------------------------------------------------------------------------


def shown(e: LadderGenerator, passed: Sequence[str], sockets: Sequence[str] = ()) -> list[str]:
    """What the person says yes or no to; as :func:`.owned.shown`, for a ladder. ``passed``: the
    names of the variables that it gets."""
    g = e.gen
    out = [f"Generator {g.id}: [{g.cwd}] {g.command}"]
    out += owned.escaped("the command", g.command) + owned.escaped("its folder", g.cwd)
    if g.owns:
        folders = ", ".join(f"{o}/" for o in g.owns)
        out.append(f"  This command may rewrite everything in: {folders}")
    if g.owns_files:
        files = ", ".join(g.owns_files)
        out.append(f"  This command may replace each of these single files as a whole: {files}")
    if e.scratch:
        folders = ", ".join(f"{s}/" for s in e.scratch)
        out.append(
            f"  This command may also leave build output in: {folders}. git ignores that, so it is in "
            "no change; nobody looks at it and it is not taken back, also when the command fails. "
            "Later runs of the command and the checks of the same task find it there"
        )
    for o in (*g.everything, *e.scratch):
        out += owned.escaped("a name", o)
    how = "without the network"
    if g.online:
        how = "with the network"
    elif g.databases:
        how += ", with the databases of this computer"
    reads = ", ".join(e.inputs)
    out.append(
        "  it is for ladders: it runs without another question after each round in which an agent "
        + (f"changed what it reads ({reads})" if reads else "changed any other file")
        + f", in the sandbox of the setup commands, {how}"
    )
    out += owned.escaped("what it reads", reads)
    out.append(
        "  at the start and at the end of a ladder "
        + ("its check says" if g.check else "it runs once more, in a copy, to see")
        + " whether its files are current"
    )
    if g.check:
        out.append(f"  its check, {how}: {g.check}")
        out += owned.escaped("its check", g.check)
    if g.online:
        out.append(
            "  ! After agents have written code, this command runs it with the network: the "
            "internet, your local network and every service on this computer, not only the "
            "database. "
            + (f"It gets these variables: {', '.join(passed)}. " if passed else "")
            + "That code can send the project's source"
            + (" and these values" if passed else "")
            + " away, also when the project is private. What it does in the database is not taken "
            "back."
        )
    elif g.databases:
        out.append(
            "  ! After agents have written code, this command runs it with the databases of this "
            "computer. It may read, change and delete what your user can in "
            + (f"these: {', '.join(sockets)}. " if sockets else "them (none is open now). ")
            + (f"It gets these variables: {', '.join(passed)}. " if passed else "")
            + "llm-gate cannot take back what it does there. A superuser of the server can start "
            "programs outside the sandbox."
        )
    if g.why:
        out.append(f"  why: {one_line(g.why, 600)}")
    out.append(
        f"  A yes covers this entry and the content of {' and '.join(e.scripts)} as it is now: when "
        "one of them changes, you are asked again. It does not cover the files that the scripts "
        "call, import or read. Agents may change those, and they run here all the same."
    )
    return out


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="llm-gate generators",
        description=f"The commands of {GENERATORS_FILE}, which own folders of the project, and "
        "your word on each. It is kept on this machine, not in the project.",
    )
    p.add_argument("action", nargs="?", choices=("list", "approve", "refuse"), default="list")
    p.add_argument("id", nargs="?", default="", help="which one, for approve and refuse")
    p.add_argument("--cwd", type=Path, default=Path("."), help="a folder of the project")
    return p


def main(
    argv: list[str] | None = None,
    *,
    out: TextIO | None = None,
    err: TextIO | None = None,
    reader: Callable[[str], str] = input,
    terminal: bool | None = None,
) -> int:
    """``terminal``: can a person be asked? Exit code 1 when they did not say yes."""
    out, err = out or sys.stdout, err or sys.stderr
    args = parser().parse_args(argv)
    if terminal is None:
        terminal = sys.stdin is not None and sys.stdin.isatty() and sys.stdout.isatty()
    try:
        if (args.action == "list") == bool(args.id):
            raise SetupError("list takes no ID; approve and refuse need one")
        root = find_root(args.cwd.resolve())
        if not is_repo(root):
            raise SetupError(f"{root} is not a git repository")
        return _run(args.action, args.id, root, out, reader if terminal else None)
    except (SetupError, WorkspaceError, ValueError, OSError) as exc:
        # Names from the file may not move the cursor.
        said = "\n".join(map(printable, str(exc).split("\n")))
        err.write(f"llm-gate generators: {said}\n")
        return 2
    except KeyboardInterrupt:
        err.write("\n")
        return 130


def _run(
    action: str, gid: str, root: Path, out: TextIO, reader: Callable[[str], str] | None
) -> int:
    tree, cfg = snapshot(root), _setup()
    entries, tracked = load(root, tree), owned.Tracked(root, tree)
    rules = Policy.load(root, Settings.from_config().permissions, user_permissions_file())
    wrong = problems(root, tracked, entries, rules)
    if action == "list":
        for e, word, what in words(root, tracked, entries, cfg):
            when = (_said(root).get(e.gen.id) or {}).get("when", "")
            says = {
                "yes": f"approved on {when}",
                "no": f"refused on {when}",
                "none": "not approved",
                "changed": f"changed since your word of {when}: {what}",
            }[word]
            out.write(f"{e.gen.id}  {says}\n  [{e.gen.cwd}] {e.gen.command} → {e.gen.folders}\n")
            out.writelines(f"  ! {why}\n" for i, why in wrong if i == e.gen.id)
        if not entries:
            out.write(f"no generators: {GENERATORS_FILE} is not there or names none\n")
        return 0
    named = [x for x in entries if x.gen.id == gid]
    if not named:
        raise SetupError(f"{GENERATORS_FILE} has no generator {gid!r}")
    e = named[0]
    content = _content(e, tracked)
    gets = _gets(e.gen, cfg)
    if action == "approve":
        if mine := [why for i, why in wrong if i == gid]:
            raise SetupError(f"{gid} cannot be used: {'; '.join(mine)}")
        if not cfg.sandbox:
            raise SetupError(
                "new.setup.sandbox is false: a generator would run code of agents with all of your "
                "rights, so it cannot be approved"
            )
        if reader is None:
            raise SetupError("a yes needs a terminal: a person reads what it is for and answers")
        socks = setup_run.database_sockets() if e.gen.databases else ()
        lines = shown(e, gets, list(dict.fromkeys(os.path.realpath(s) for s in socks)))
        said = (
            owned.warning(owned.unmarked(root, e.gen.everything)),
            owned.tests_in(root, e.gen.owns),
            owned.steering(e.gen.owns_files),
        )
        lines += [f"  ! {x}" for x in said if x]
        out.write("\n".join(lines) + "\n")
        out.flush()
        try:
            answer = reader("  May it run and own them? [y]es / [N]o: ").strip().lower()
        except EOFError:
            answer = ""
        if answer not in ("y", "yes"):
            out.write("nothing was changed; `refuse` keeps a no\n")
            return 1
    row = {
        **content,
        "digest": digest(content),
        "approved": action == "approve",
        "when": date.today().isoformat(),
        "pass_env": gets,
    }
    _keep(root, gid, row)
    word = "approved" if action == "approve" else "refused"
    out.write(f"{gid}: {word}, on this machine\n")
    return 0


__all__ = [
    "GENERATORS_FILE",
    "LadderGenerator",
    "days",
    "digest",
    "load",
    "main",
    "parse",
    "problems",
    "shown",
    "standing",
    "words",
]
