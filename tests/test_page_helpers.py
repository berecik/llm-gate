# SPDX-License-Identifier: AGPL-3.0-or-later
"""The page side of the kit (``agent/kit/page.tsx`` and ``setup.ts``): what the tests of a page
import. The proof needs real packages, so it runs only when ``LLM_GATE_PAGE_KIT_MODULES`` names
a folder whose ``node_modules`` has vitest, react, react-dom, @testing-library/react and jsdom.
Nothing is written there."""

from __future__ import annotations

import fnmatch
import json
import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest
from tiny_service import CONTRACT

from llm_gate.agent.judgekit import kit_for
from llm_gate.agent.kitonly import EXAMPLE
from llm_gate.agent.pagekit import kit_files, page_kit, routes_of
from llm_gate.agent.pagenames import read_names
from llm_gate.agent.pageplace import kit_at, kit_fits

MODULES = os.environ.get("LLM_GATE_PAGE_KIT_MODULES", "")
needs_modules = pytest.mark.skipif(
    not (MODULES and shutil.which("node")),
    reason="LLM_GATE_PAGE_KIT_MODULES names no folder with node_modules, or there is no node",
)


def control(kind: str, name: str = "", shown: str = "start") -> dict[str, str]:
    return {"kind": kind, "name": name, "owner": "b1", "shown": shown}


def region(role: str, name: str, *controls: dict[str, str], **more: Any) -> dict[str, Any]:
    head = {"role": role, "name": name, "owner": "b1", "users": [], "shown": "start"}
    return {**head, "controls": list(controls), **more}


ROW = {
    "role": "listitem",
    "collection": "/books",
    "key": "title",
    "controls": [control("checkbox", "Returned"), control("button", "Delete")],
}
NAMES = {
    "version": 1,
    "page": "web",
    "regions": [
        region(
            "region",
            "Books",
            control("combobox", "Rack"),
            control("text", "No books yet", "later"),
            control("alert", "", "later"),
            control("switch", "Late"),
            row=ROW,
        ),
        region(
            "form",
            "Add a book",
            control("textbox", "Title"),
            control("date", "Due"),
            control("combobox", "Rack"),
            control("button", "Add"),
            control("alert", "", "later"),
            control("text", "A title is required", "later"),
        ),
        region(
            "region",
            "Racks",
            control("button", "Refresh"),
            row={
                "role": "row",
                "collection": "/racks",
                "key": "name",
                "controls": [control("button", "{name}")],
            },
        ),
        region("dialog", "Settings", control("password", "Code", "later"), shown="later"),
    ],
    "said": [],
}

#: The page. The form is inside the region with the list, and both have a "Rack".
APP = """\
import { type FormEvent, useEffect, useState } from "react";

type Book = { id: number; title: string; rack_name: string; due_date: string | null; returned: boolean };
type Rack = { id: number; name: string };
let loads = 0; // kept by the module: a new page starts at 0

async function ask(method: string, path: string, body?: unknown) {
  const headers = { "Content-Type": "application/json" };
  const got = await fetch(path, { method, headers, body: body ? JSON.stringify(body) : undefined });
  const data = got.status === 204 ? null : await got.json();
  if (!got.ok) throw new Error(data.detail);
  return data;
}

export default function App() {
  const [books, setBooks] = useState<Book[]>([]);
  const [racks, setRacks] = useState<Rack[]>([]);
  const [only, setOnly] = useState(localStorage.getItem("only") ?? "");
  const [form, setForm] = useState({ title: "", due: "", rack: "" });
  const [message, setMessage] = useState("");
  const [times, setTimes] = useState(0);
  const [late, setLate] = useState(false);
  const show = async () => {
    setBooks(await ask("GET", only ? `/books?rack_id=${only}` : "/books"));
    setRacks(await ask("GET", "/racks"));
    setTimes(++loads);
  };
  useEffect(() => void show(), [only]);
  const add = async (e: FormEvent) => {
    e.preventDefault();
    try {
      const due_date = form.due || null;
      await ask("POST", "/books", { title: form.title, rack_id: Number(form.rack), due_date });
      setMessage("");
      await show();
    } catch (e) {
      setMessage((e as Error).message);
    }
  };
  const change = async (id: number, body: object) => {
    await ask("PATCH", `/books/${id}`, body);
    await show();
  };
  const options = racks.map((r) => <option key={r.id} value={r.id}>{r.name}</option>);
  return (
    <main title={`loaded ${times} times`}>
      <section aria-label="Books">
        <label>
          Rack
          <select aria-label="Rack" value={only} onChange={(e) => {
            localStorage.setItem("only", e.target.value);
            setOnly(e.target.value);
          }}>
            <option value="">All</option>
            {options}
          </select>
        </label>
        <button role="switch" aria-checked={late} onClick={() => setLate(!late)}>Late</button>
        <div role="alert"></div>
        <ul>
          {books.length === 0 && <li>No books yet</li>}
          {books.map((b) => (
            <li key={b.id}>
              {b.title} ({b.rack_name}) <span>{b.due_date}</span>
              <label>
                <input type="checkbox" checked={b.returned}
                  onChange={(e) => void change(b.id, { returned: e.target.checked })} />
                Returned
              </label>
              <button onClick={() => void ask("DELETE", `/books/${b.id}`).then(show)}>Delete</button>
            </li>
          ))}
        </ul>
        <form aria-label="Add a book" onSubmit={(e) => void add(e)}>
          <label>Title <input value={form.title}
            onChange={(e) => setForm({ ...form, title: e.target.value })} /></label>
          <label>Due <input type="date" value={form.due}
            onChange={(e) => setForm({ ...form, due: e.target.value })} /></label>
          <select aria-label="Rack" value={form.rack}
            onChange={(e) => setForm({ ...form, rack: e.target.value })}>
            <option value="">-</option>
            {options}
          </select>
          <button>Add</button>
          <p role="alert">{message}</p>
        </form>
      </section>
      <section aria-label="Racks">
        <button>Refresh</button><button>Refresh</button>
        <table>
          <thead><tr><th>Name</th></tr></thead>
          <tbody>{racks.map((r) => <tr key={r.id}><td>
            <button onClick={() => setOnly(String(r.id))}>{r.name}</button>
          </td></tr>)}</tbody>
        </table>
      </section>
    </main>
  );
}
"""

GOOD = """\
import { afterAll, expect, test } from "vitest";
import { api, checked, choose, chosen, control, day, eventually, fill, gone, open, press, region, reload, row, rows } from "./kit/page";

const racks = () => api.seed("/racks", [{ name: "Hall" }, { name: "Attic" }]);
const shown = (key: string) => eventually(() => row("Books", key));

test("a seeded row is there", async () => {
  racks();
  api.seed("/books", { title: "Atlas", rack_id: 1 });
  await open(); // with what it loads first
  expect(row("Books", "Atlas").textContent).toContain("Hall");
  expect(rows("Books")).toHaveLength(1);
  expect(rows("Racks").map((r) => r.textContent)).toEqual(["Hall", "Attic"]);
  expect(region("Books").contains(region("Add a book"))).toBe(true);
});

test("each test begins with an empty service, storage and page", async () => {
  await open();
  expect(rows("Books")).toEqual([]);
  expect(control("Books", "text", "No books yet").tagName).toBe("LI");
  expect(gone(() => row("Books", "Atlas"))).toBe(true);
  expect(gone(() => region("Settings"))).toBe(true);
  expect(gone(() => control("Books", "alert"))).toBe(true); // it is there, and empty
});

test("a new book is sent and shown, and a reload keeps it", async () => {
  racks();
  await open();
  await eventually(() => choose(control("Add a book", "combobox", "Rack"), "Attic"));
  fill(control("Add a book", "textbox", "Title"), "Birds");
  fill(control("Add a book", "date", "Due"), day(1));
  press(control("Add a book", "button", "Add"));
  const before = await shown("Birds");
  expect(api.sent("POST", "/books")).toEqual([{ title: "Birds", rack_id: 2, due_date: day(1) }]);
  await reload();
  expect(before.isConnected).toBe(false);
  expect(api.rows("/books")).toMatchObject([{ id: 1, title: "Birds", rack_name: "Attic" }]);
  expect((await shown("Birds")).textContent).toContain(day(1));
  await eventually(() => expect(document.querySelector("main")?.title).toBe("loaded 1 times"));
});

test("the filter, which the page keeps in the storage", async () => {
  racks();
  api.seed("/books", [{ title: "Atlas", rack_id: 1 }, { title: "Birds", rack_id: 2 }]);
  await open();
  await shown("Birds");
  choose(control("Books", "combobox", "Rack"), "Hall");
  await eventually(() => expect(gone(() => row("Books", "Birds"))).toBe(true));
  await reload();
  await shown("Atlas");
  expect(rows("Books")).toHaveLength(1);
});

test("a control that has the name of its row, and what is chosen", async () => {
  racks();
  await open();
  const attic = await eventually(() => row("Racks", "Attic"));
  expect(rows("Racks")).toHaveLength(2);
  expect(chosen(control("Books", "combobox", "Rack"))).toBe("All");
  press(control(attic, "button", "{name}"));
  await eventually(() => expect(chosen(control("Books", "combobox", "Rack"))).toBe("Attic"));
  expect(checked(control("Books", "switch", "Late"))).toBe(false);
  press(control("Books", "switch", "Late"));
  expect(checked(control("Books", "switch", "Late"))).toBe(true);
});

test("a control of one row", async () => {
  racks();
  api.seed("/books", [{ title: "Atlas", rack_id: 1 }, { title: "Birds", rack_id: 2 }]);
  await open();
  await shown("Birds");
  press(control(row("Books", "Birds"), "checkbox", "Returned"));
  await eventually(() =>
    expect(checked(control(row("Books", "Birds"), "checkbox", "Returned"))).toBe(true));
  expect(checked(control(row("Books", "Atlas"), "checkbox", "Returned"))).toBe(false);
  expect(api.sent("PATCH", "/books/2")).toEqual([{ returned: true }]);
  press(control(row("Books", "Atlas"), "button", "Delete"));
  await eventually(() => expect(rows("Books")).toHaveLength(1));
  expect(api.sent("DELETE", "/books/{id}")).toHaveLength(1);
});

test("a refusal is told", async () => {
  api.answer("POST", "/books", 409, { detail: "The rack is full" });
  await open();
  press(control("Add a book", "button", "Add"));
  const alert = await eventually(() => control("Add a book", "alert"));
  expect(alert.textContent).toBe("The rack is full");
});

test("a page that still loads when its test ends does no harm", async () => {
  api.answer("GET", "/books", 200, () => new Promise((done) => setTimeout(done, 300, [])));
  await open();
});
afterAll(() => new Promise((done) => setTimeout(done, 400)));
"""

#: Test name → what its failure says. Each one fails.
WRONG = {
    "wrong region": ('region("Shelves")', ('KitError: no region "Shelves" in names.json; the names'
                     ' are: "Books", "Add a book", "Racks", "Settings"')),
    "wrong control": ('await eventually(() => control("Books", "button", "Add"))',
                      ('KitError: no control button "Add" for "Books" in names.json; the names are:'
                      ' combobox "Rack", text "No books yet", alert')),
    "of the row": ('control("Books", "button", "Delete")', "KitError: no control button"),
    "gone is no way out": ('expect(gone(() => region("Shelves"))).toBe(true)', "KitError: no region"),
    "gone needs its place": ('expect(gone(() => control("Settings", "password", "Code"))).toBe(true)',
                             'PageError: the region "Settings" (role dialog) is not on the page'),
    "twice": ('control("Racks", "button", "Refresh")',
              'PageError: button "Refresh" in "Racks" is on the page 2 times'),
    "missing": ('control("Add a book", "alert")',
                ('PageError: alert in "Add a book" is not on the page; of its names there are:'
                ' textbox "Title", date "Due", combobox "Rack", button "Add"')),
    "no such row": ('row("Racks", "Cellar")', 'the rows are: "Hall"'),
    "no such day": ('fill(control("Add a book", "date", "Due"), "1.2.2030")',
                    'KitError: fill: a date field never has "1.2.2030"'),
    "no such option": ('choose(control("Books", "combobox", "Rack"), "Cellar")',
                       'the options are: "All", "Hall"'),
    "no key": (('await reload(); await eventually(() => expect(rows("Racks")).toHaveLength(1));'
                ' control(rows("Racks")[0]!, "button", "{name}")'),
               'KitError: find the row with row("Racks", …): "{name}" is what it was found by'),
    "nothing to choose": ('chosen(control("Add a book", "button", "Add"))', "KitError: chosen is for"),
    "nothing to tick": ('checked(control("Add a book", "button", "Add"))', "KitError: checked is for"),
    "wrong path": ('await eventually(() => api.sent("POST", "/shelves"))',
                   "sent: POST /shelves is not in the contract"),
    "open twice": ("await open()", "KitError: open: the page is open already"),
    "a guess": ('await fetch("/books?overdue=true"); expect(1).toBe(2)', "expected 1 to be 2"),
}  # fmt: skip
BAD = """\
import { expect, test } from "vitest";
import { api, checked, choose, chosen, control, eventually, fill, gone, open, region, reload, row, rows } from "./kit/page";
""" + "".join(
    f"""
test("{name}", async () => {{
  api.seed("/racks", {{ name: "Hall" }});
  await open();
  await eventually(() => row("Racks", "Hall"));
  {code};
}});
"""
    for name, (code, _) in WRONG.items()
)

CONFIG = """\
export default {
  test: { environment: "jsdom", include: ["accept/*.tsx"], setupFiles: ["accept/kit/setup.ts"] },
};
"""
TS_CONFIG = {
    "compilerOptions": {
        "strict": True, "noEmit": True, "jsx": "react-jsx", "module": "esnext",
        "moduleResolution": "bundler", "target": "es2022", "lib": ["es2023", "dom", "dom.iterable"],
        "resolveJsonModule": True, "skipLibCheck": True, "types": [],
        "erasableSyntaxOnly": True,  # as in a new project of vite
    },
    "include": ["accept", "src"],
}  # fmt: skip


def link_packages(folder: Path) -> None:
    """Gives ``folder`` a ``node_modules`` of its own with links to the packages, because vite
    and vitest write into that folder."""
    there = Path(MODULES, "node_modules")
    for package in (*there.glob("[!.@]*"), *there.glob("@*/*")):
        link = folder / "node_modules" / package.relative_to(there)
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(package.resolve())
    (folder / "node_modules/.bin").mkdir()
    (folder / "node_modules/.bin/vitest").symlink_to("../vitest/vitest.mjs")


def write(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")


def project(root: Path) -> Path:
    """A project with the page and its tests."""
    link_packages(root)
    files = {
        "package.json": '{"type": "module"}',
        "tsconfig.json": json.dumps(TS_CONFIG),
        "vitest.config.mjs": CONFIG,
        "src/App.tsx": APP,
        "accept/good.tsx": GOOD,
        "accept/bad.tsx": BAD,
    }
    kit = page_kit(NAMES, routes_of(CONTRACT))
    write(root, files | {f"accept/kit/{name}": text for name, text in kit.items()})
    return root


def run(root: Path, *command: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["node", *command], cwd=root, capture_output=True, text=True, timeout=180, check=False,
    )  # fmt: skip


@needs_modules
def test_the_helpers_on_a_real_page(tmp_path: Path) -> None:
    root = project(tmp_path)
    report = ("--reporter=default", "--reporter=json", "--outputFile.json=out.json")
    ran = run(root, "node_modules/vitest/vitest.mjs", "run", *report)
    said = ran.stdout + ran.stderr
    assert (root / "out.json").is_file(), said
    files = json.loads((root / "out.json").read_text("utf-8"))["testResults"]
    got = {
        t["title"]: (t["status"], "\n".join(t["failureMessages"]))
        for f in files
        for t in f["assertionResults"]
    }
    good = re.findall(r'^test\("(.*?)"', GOOD, re.MULTILINE)
    assert {n: got.get(n) for n in good} == {n: ("passed", "") for n in good}, said
    assert set(got) == {*good, *WRONG}, said
    for name, (_, why) in WRONG.items():
        status, message = got[name]
        assert status == "failed" and why in message, f"{name}: {message}"
    # What the stand-in guessed is told for the test that failed.
    assert 'had to guess in "a guess":\n  GET /books: the parameter "overdue" was left out' in said
    assert said.count("had to guess") == 1
    # One React for all, and nothing left over from a page whose test is done.
    assert not re.search(r"act\(|Invalid hook call|Unhandled", said), said


@needs_modules
def test_the_types_of_the_kit(tmp_path: Path) -> None:
    if not Path(MODULES, "node_modules/typescript/bin/tsc").is_file():
        pytest.skip("typescript is not there")
    ran = run(project(tmp_path), "node_modules/typescript/bin/tsc", "-p", ".")
    assert (ran.returncode, ran.stdout) == (0, "")


#: A module that changes the DOM before its own tests run.
SETUP = 'Element.prototype.getAttribute = () => "changed by the module";\n'
MODULE_CONFIG = 'export default { test: { environment: "jsdom", setupFiles: ["src/setup.ts"] } };\n'
OWN_TEST = """\
import { expect, test } from "vitest";
test("the setup of the module", () => {
  expect(document.body.getAttribute("x")).toBe("changed by the module");
});
"""
#: The pattern that llm-gate shows to the writer of a test, for the page here, and one test more.
OURS = {"Items": "Books", "Add an item": "Add a book", "/items": "/books", "Done": "Returned",
        "Nothing to buy": "No books yet"}  # fmt: skip
ACCEPT = (
    re.sub("|".join(OURS), lambda m: OURS[m[0]], EXAMPLE)
    + """
test("b1 no setup of the module", async () => {
  await open();
  expect(rows("Books")).toEqual([]);
  expect(control("Add a book", "date", "Due").getAttribute("type")).toBe("date");
});
"""
)


@needs_modules
@pytest.mark.skipif(shutil.which("make") is None, reason="make is not installed")
@pytest.mark.parametrize("path", ["web", "."])
def test_the_acceptance_run_of_a_page_with_a_kit(tmp_path: Path, path: str) -> None:
    """The makefile, the settings and the folders are those that llm-gate writes."""
    folder = tmp_path / path
    link_packages(folder)
    packages = ("vitest", "react", "react-dom", "@testing-library/react", "jsdom", "typescript")
    manifest = {"name": "page", "type": "module", "devDependencies": dict.fromkeys(packages, "*")}
    files = {
        "package.json": json.dumps(manifest),
        "tsconfig.json": json.dumps({**TS_CONFIG, "include": ["src"]}),
        "vitest.config.mjs": MODULE_CONFIG,
        "src/App.tsx": APP,
        "src/setup.ts": SETUP,
        "src/own.test.ts": OWN_TEST,
    }
    write(folder, files)
    assert kit_fits(tmp_path, path, "page", CONTRACT)
    kit = kit_for(tmp_path, path, "page", "cli", role="page")
    assert kit is not None
    test = kit.test_file("b1")
    write(tmp_path, {"acceptance/page.mk": kit.makefile, **kit.files, test: ACCEPT})
    write(tmp_path, kit_at(path, "page", NAMES, CONTRACT))

    def make(target: str) -> tuple[int, str]:
        ran = subprocess.run(
            ["make", "-f", "acceptance/page.mk", target], cwd=tmp_path,
            capture_output=True, text=True, timeout=300, check=False,
        )  # fmt: skip
        return ran.returncode, re.sub(r"\x1b\[[\d;]*m", "", ran.stdout + ran.stderr)

    code, said = make("unit")
    assert code == 0 and "1 passed" in said, said  # the setup of the module does what it says
    code, said = make("acceptance")
    assert code == 0 and re.search(r"Tests +3 passed \(3\)", said), said
    if kit.types and (folder / "node_modules/typescript/bin/tsc").is_file():
        ran = run(tmp_path, str(folder / "node_modules/typescript/bin/tsc"), "--noEmit",
                  "--pretty", "false", "-p", "acceptance/page/tsconfig.json")  # fmt: skip
        assert (ran.returncode, ran.stdout) == (0, "")

    # Before the page is built each test fails by itself, and says why.
    (folder / "src/App.tsx").unlink()
    code, said = make("acceptance")
    where = "src/App" if path == "." else f"{path}/src/App"
    assert code != 0 and re.search(r"Tests +3 failed \(3\)", said), said
    assert f"not built yet: {where}" in said, said


# -- without packages --------------------------------------------------------------------------------


def test_the_files_of_a_kit() -> None:
    routes = routes_of(CONTRACT)
    files = page_kit(NAMES, routes, "../../../web/src/Main", "Main")
    own = {"page.tsx", "find.ts", "setup.ts", "state.ts", "standin.d.mts"}
    assert set(files) == {*kit_files(), *own, "entry.ts", "names.json", "routes.json"}
    assert read_names(files["names.json"])[1] == []
    assert json.loads(files["routes.json"]) == routes
    assert 'export { Main as App } from "../../../web/src/Main";' in files["entry.ts"]
    assert 'export { default as App } from "../../src/App";' in page_kit(NAMES, routes)["entry.ts"]
    with pytest.raises(ValueError):
        page_kit(NAMES, routes, export="a b")

    told = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text("utf-8"))
    globs = told["tool"]["setuptools"]["package-data"]["llm_gate"]
    for name in (*kit_files(), *own):
        assert any(fnmatch.fnmatch(f"agent/kit/{name}", g) for g in globs)
        assert files[name].startswith("// SPDX-License-Identifier: AGPL-3.0-or-later\n")
        if name in kit_files():  # the stand-in needs nothing but the language and its own files
            assert not re.search(r'^import .* from "[^.]', files[name], re.MULTILINE), name
        for there in re.findall(r'(?:from |import\()"(\./.*?)"', files[name]):
            assert {there[2:], f"{there[2:]}.ts", f"{there[2:]}.tsx"} & set(files), there


def test_the_helpers_keep_to_what_is_always_there() -> None:
    kit = page_kit(NAMES, routes_of(CONTRACT))
    page, both = kit["page.tsx"], kit["page.tsx"] + kit["find.ts"]
    assert "user-event" not in both and "document.querySelector" not in both
    assert "expect(" not in both  # that is for the test
    packages = set(re.findall(r'from "([^."][^"]*)"', both))
    assert packages == {"@testing-library/react", "react", "vitest"}
    exported = set(re.findall(r"^export (?:async )?(?:function|const) (\w+)", page, re.MULTILINE))
    for names in re.findall(r"^export \{(.*?)\}", page, re.MULTILINE):
        exported |= {n.strip() for n in names.split(",")}
    helpers = "open reload region control row rows gone fill press choose chosen checked eventually day api"
    assert exported == {*helpers.split(), "KitError", "PageError"}
