# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a README names, held against what is there."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import test_judge_kit as kit
from agent_fake import FakeModel
from test_add_module import add, make_project
from test_cascade import _env, make_repo  # noqa: F401 — autouse fixture
from test_new_project import files

from llm_gate.agent.docsclaims import false_claims

README = "apps/web/README.md"
FILES = {
    "Makefile": "check:\n\ttrue\nrun-api: check\n\ttrue\n",
    "acceptance/web.mk": "check smoke:\n\ttrue\nacceptance:\n\ttrue\n",
    "apps/web/package.json": json.dumps({"scripts": {"dev": "vite", "test": "vitest"}}),
    "apps/web/src/App.tsx": "x\n",
    "contracts/api.yaml": "x\n",
    ".gitignore": "*.sqlite3\nreports/\n",
}


def said(tmp_path: Path, text: str) -> list[str]:
    root = make_repo(tmp_path / "p", "")
    for name, content in {**FILES, README: text}.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(content)
    return false_claims(root, README)


@pytest.mark.parametrize(
    "text",
    [
        "`make -f acceptance/web.mk acceptance ONLY=x`, `make check`, `cd apps/web && npm run dev`",
        "`npm test`, `npm install`, `npm --prefix apps/web run dev`, `make TARGET`, there is no `make lint`",
        "`src/App.tsx`, `App.tsx`, [the interface](../../contracts/api.yaml), `apps/web/`, `src`",
        "`GET /api/items`, `/login`, `https://example.org/a.py`, `@scope/pkg`, `text/html`, `and/or`",
        "`.env.local`, `node_modules/x`, `dist/index.html`, `db.sqlite3`, `reports/a.html`, `src/*.tsx`",
        "`.js`, `.mjs`, `.cjs`, `.d.ts`, `.test.ts`, `Node.js`, `../../apps/web/src/...`, `src/.../a.ts`",
        "[code](../../apps/web/src/...), `npm run ...`, `make ...`",
        "```sh\n# make it so\n$ make run-api  # starts it\nmake -C ../.. check\ncd apps/web\nnpm run test\n```",
    ],
)
def test_what_is_there_or_no_claim(tmp_path: Path, text: str) -> None:
    assert said(tmp_path, text) == []


@pytest.mark.parametrize(
    ("text", "what"),
    [
        (
            "`make -f acceptance/web.mk deploy`",
            "`make -f acceptance/web.mk deploy`: there is no such",
        ),
        ("```\nmake serve\n```", "`make serve`: there is no such target"),
        ("`make -f acceptance/other.mk check`", "there is no acceptance/other.mk"),
        ("`npm run build`", "has the script `build`"),
        ("`npm start`", "has the script `start`"),
        ("`.eslintrc.js`", "`.eslintrc.js`: there is no such file"),
        ("`src/api/client.ts`", "`src/api/client.ts`: there is no such file"),
        ("The code is in `src/routes/`.", "`src/routes/`: there is no such file"),
        ("[more](docs/GUIDE.md#start)", "`docs/GUIDE.md`: there is no such file"),
    ],
)
def test_what_is_not_there(tmp_path: Path, text: str, what: str) -> None:
    (found,) = said(tmp_path, text)
    assert what in found


def build(tmp_path: Path, *docs: str) -> tuple[dict[str, Any], list[str]]:
    name = "apps/table/README.md"
    root = make_project(tmp_path / "p")
    left = [files(**{name: d}) for d in docs]
    script = kit.script(kit.one(kit.F1, kit.test_of("f1")), kit.one(kit.F2, kit.test_of("f2")))

    def answer(body: dict[str, Any], idx: int) -> Any:
        last = body["messages"][-1]
        if last["role"] == "user" and f"Write {name}" in str(last["content"]):
            return left.pop(0)
        return script(body, idx)

    with FakeModel(answer) as fake:
        _, r = add(fake, root, tmp_path, "--allow-setup", spec=kit.SPEC, setup_runner=kit.setup)
        users = [b["messages"][-1] for b in fake.bodies]
    return r, [
        str(m["content"])
        for m in users
        if m["role"] == "user" and f"Write {name}" in str(m["content"])
    ]


CHECK = "`make -f acceptance/table.mk check`"


def test_a_false_claim_goes_back_and_then_to_the_person(tmp_path: Path) -> None:
    r, asked = build(tmp_path, f"{CHECK} `make serve`\n", f"{CHECK} `src/gone.py`\n")
    assert r["error"] == "", r
    assert "`make serve`: there is no" not in asked[0] and "`make serve`: there is no" in asked[1]
    # The worker is told what is there, not what was planned.
    assert "targets of `make -f acceptance/table.mk`" in asked[0]
    assert kit.SPEC["features"][0]["text"] not in asked[0]
    docs = next(s for s in r["stages"] if s["name"] == "docs")
    assert docs["status"] == "unreviewed" and "does not exist" in docs["detail"]
    assert any("names what does not exist" in n and "src/gone.py" in n for n in r["notices"])


def test_a_true_document_is_no_notice(tmp_path: Path) -> None:
    r, asked = build(tmp_path, f"{CHECK} `apps/table/table/__main__.py`\n")
    assert len(asked) == 1 and not any("does not exist" in n for n in r["notices"]), r["notices"]
