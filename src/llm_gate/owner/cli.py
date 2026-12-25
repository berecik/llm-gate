# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate-owner`` — the owner's command line for notices and questions.

    llm-gate-owner say "Build finished"   speak now, in the current language
    llm-gate-owner lang [pl|en]           show or switch the language
    llm-gate-owner questions              open questions from the agents
    llm-gate-owner answer <id> <choice>   yes / no, an option number or its text
    llm-gate-owner notices [-n 20]        what was said, held or dropped
    llm-gate-owner quiet on|off           hold notices until switched off

Works on the gateway's machine (files under the runtime and state
directories); see docs/OWNER-NOTICES.md.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime

from llm_gate.owner import notify as owner_notify


def _say(args: argparse.Namespace) -> int:
    res = owner_notify.notify(
        " ".join(args.text),
        kind=args.kind,
        priority=args.priority or "normal",
        source="cli",
        lang=args.lang or "",
        force=True,
    )
    print(res["status"])
    return 0 if res["status"] == "queued" else 1


def _lang(args: argparse.Namespace) -> int:
    if not args.code:
        print(owner_notify.current_language())
        return 0
    owner_notify.set_language(args.code)
    print(f"asked the voice assistant to switch to {args.code}")
    return 0


def _questions(args: argparse.Namespace) -> int:
    rows = owner_notify.questions(open_only=not args.all)
    if not rows:
        print("no open questions")
        return 0
    for q in rows:
        left = max(0, int(float(q["expires"]) - datetime.now().timestamp()))
        opts = " | ".join(f"{i}: {o}" for i, o in enumerate(q["options"], 1)) or "yes | no"
        state = f"{q['status']}" + (f" ({left}s left)" if q["status"] == "open" else "")
        flag = "  [answer here only]" if q.get("cli_only") else ""
        if owner_notify.is_client(q):
            flag += f"  [{q['source']}]"
        print(
            f"{q['id']}  {state}{flag}\n    {q['text']}\n    {opts}"
            + (f"\n    → {q['answer']} (by {q['via']})" if q.get("answer") else "")
        )
    return 0


def _answer(args: argparse.Namespace) -> int:
    res = owner_notify.answer(args.id, " ".join(args.choice), via="cli")
    if res["ok"]:
        print(f"answered: {res['question']['answer']}")
        return 0
    print(f"not recorded: {res['reason']}", file=sys.stderr)
    return 1


def _notices(args: argparse.Namespace) -> int:
    for e in owner_notify.history(args.n):
        when = datetime.fromtimestamp(float(e.get("ts", 0))).strftime("%m-%d %H:%M")
        print(f"{when}  {e.get('status', ''):8} {e.get('kind', ''):9} {e.get('text', '')}")
    return 0


def _quiet(args: argparse.Namespace) -> int:
    owner_notify.set_quiet(args.state == "on")
    print(f"quiet {args.state}")
    return 0


def main(argv: list[str] | None = None) -> int:
    doc = (__doc__ or "").splitlines()
    ap = argparse.ArgumentParser(prog="llm-gate-owner", description=doc[0] if doc else "")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("say", help="speak a sentence now")
    p.add_argument("text", nargs="+")
    p.add_argument(
        "--kind", default="info", choices=[k for k in owner_notify.KINDS if k != "question"]
    )
    p.add_argument("--priority", choices=owner_notify.PRIORITIES)
    p.add_argument("--lang", choices=["pl", "en"])
    p.set_defaults(fn=_say)
    p = sub.add_parser("lang", help="show or switch the language")
    p.add_argument("code", nargs="?", choices=["pl", "en"])
    p.set_defaults(fn=_lang)
    p = sub.add_parser("questions", help="questions waiting for an answer")
    p.add_argument("--all", action="store_true", help="answered and expired too")
    p.set_defaults(fn=_questions)
    p = sub.add_parser("answer", help="answer a question")
    p.add_argument("id")
    p.add_argument("choice", nargs="+")
    p.set_defaults(fn=_answer)
    p = sub.add_parser("notices", help="recent notices")
    p.add_argument("-n", type=int, default=20)
    p.set_defaults(fn=_notices)
    p = sub.add_parser("quiet", help="hold notices")
    p.add_argument("state", choices=["on", "off"])
    p.set_defaults(fn=_quiet)
    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
