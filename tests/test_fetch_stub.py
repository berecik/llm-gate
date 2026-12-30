# SPDX-License-Identifier: AGPL-3.0-or-later
"""The stand-in for `fetch` in a page test answers by method and path
(:mod:`llm_gate.agent.fetchstub`)."""

from __future__ import annotations

import pytest

from llm_gate.agent.fetchstub import ALIKE, fetch_problem
from llm_gate.agent.judgekit import _JS_SCREEN, Limits, file_problems

#: The handler of the example before it answered by address.
OLD = """\
vi.stubGlobal("fetch", async (to: string | URL | Request, init?: RequestInit) => {
    const url = new URL(to instanceof Request ? to.url : String(to), "http://localhost");
    const body = init?.body ? JSON.parse(String(init.body)) : undefined;
    asked.push({ method: init?.method ?? "GET", path: url.pathname, body });
    return Response.json({ text: "hello Ada" }, { status: 201 });
  });"""
DATA = "Response.json([{ id: 1, url: '/x' }])"
NO = "new Response(null, { status: 404 })"


def stub(handler: str) -> str:
    return f'vi.stubGlobal("fetch", {handler});'


BY_ADDRESS = [
    stub(
        "async (to) => { const url = new URL(String(to), 'http://localhost');\n"
        f"if (url.pathname === '/api/lists') return {DATA};\nreturn {NO}; }}"
    ),
    stub(f"async (to) => {{ const path = String(to);\n return routes[path] ?? {NO}; }}"),
    stub(f"async (to) => {{ switch (String(to)) {{ case '/a': return {DATA}; }} return {NO} }}"),
    f"const f = vi.fn();\nf.mockImplementation((to) => to === '/a' ? {DATA} : {NO});\n" + stub("f"),
    stub(
        f"vi.fn(async (to, init) => {{ if (init?.method === 'POST') return {DATA}; return {NO}; }})"
    ),
    stub(f"async (...args) => (`${{args[0]}}` === '/a' ? {DATA} : {NO})"),
    stub(f"async (to) => {{ if (/\\/lists\\//.test(to)) return {DATA}; return {NO}; }}"),
    stub(f"async (to) => {{ const list = to.endsWith('/a')\n  ? {DATA}\n  : {NO}\n return list }}"),
    f"async function answer(to: string): Promise<Response> {{ return find(to); }}\n{stub('answer')}",
    f"globalThis.fetch = (async (to) => to === '/a' ? {DATA} : {NO}) as typeof fetch;",
]
ALL_ALIKE = [
    OLD,
    stub(f"async () => {DATA}"),
    stub(f"vi.fn().mockResolvedValue({DATA})"),
    stub(f"async (to) => {{ asked.push(String(to)); return {DATA}; }}"),
    stub(f"async (to) => {{ // by url: to\n last = to; return {DATA}; }}"),
    f"globalThis.fetch = vi.fn(async (_to, _init) => {DATA}) as typeof fetch;",
    "(globalThis as any).fetch = vi.fn(() => Promise.resolve({ ok: true, json: () => [] }));",
    f"const f = vi.fn();\nf.mockResolvedValue({DATA});\nwindow.fetch = f;",
    f"vi.spyOn(globalThis, 'fetch').mockResolvedValue({DATA});",
    stub(
        "async (to, init) => { const body = JSON.parse(String(init.body));\n"
        f"if (!body.name) return new Response('', {{ status: 400 }});\nreturn {DATA}; }}"
    ),
]
NOT_KNOWN = [
    stub("answering({ '/a': [] })"),
    stub("imported"),
    stub("vi.fn()"),
    stub("vi.fn().mockRejectedValue(new Error('down'))"),  # no address has data
    stub("async () => new Response('', { status: 500 })"),
    "const r = await fetch('/a');",
    f"// {stub('async () => 1')}",
]


@pytest.mark.parametrize(
    ("text", "said"),
    [
        *((text, "") for text in BY_ADDRESS),
        *((text, ALIKE) for text in ALL_ALIKE),
        *((text, "") for text in NOT_KNOWN),  # or it gives no data: let through
    ],
)
def test_only_one_that_answers_every_address_alike_is_a_problem(text: str, said: str) -> None:
    assert fetch_problem(text) == said


def test_the_judge_looks_at_the_page_tests() -> None:
    name, start = "acceptance/web/accept_hello.tsx", _JS_SCREEN.index("vi.stubGlobal")
    assert file_problems(name, _JS_SCREEN, Limits(), feature="hello") == []
    end = _JS_SCREEN.index("  const { default: App }")
    old = _JS_SCREEN[:start] + OLD + "\n" + _JS_SCREEN[end:]
    assert file_problems(name, old, Limits(), feature="hello") == [ALIKE]
    assert len(_JS_SCREEN.splitlines()) <= len(old.splitlines()) + 1
    python = f'def test_f1():\n    assert run("""{stub("async () => 1")}""")\n'
    assert file_problems("test_f1.py", python, Limits(), feature="f1") == []


@pytest.mark.parametrize(
    ("line", "found"),
    [
        ("const names = el.labels?.map((l) => l.textContent);", True),
        ("const ok = (c.labels ?? []).some((l) => /mine/i.test(l.textContent ?? ''));", True),
        ("document.querySelectorAll('li').filter((x) => x.id);", True),
        ("expect(box.classList.includes('done')).toBe(true);", True),
        ("Array.from(el.labels ?? []).map((l) => l.textContent);", False),
        ("[...document.querySelectorAll('li')].map((x) => x.id);", False),
        ("el.labels?.forEach((l) => seen.push(l));", False),
        ("const labels = rows.map((r) => r.label);", False),
        ("screen.getAllByRole('listitem').map((x) => x.textContent);", False),
    ],
)
def test_a_list_of_the_dom_is_no_array(line: str, found: bool) -> None:
    text = f'import {{ test }} from "vitest";\ntest("f1 shows", () => {{\n  {line}\n}});\n'
    said = file_problems("acceptance/web/accept_f1.tsx", text, Limits(), feature="f1")
    assert any("list of the DOM" in x for x in said) is found, said


MOVED = """\
function group(name: string) {
  const holder = document.createElement("div");
  const heading = screen.getByText(name);
  holder.appendChild(heading@COPY@);
  for (let n = heading.nextElementSibling; n; n = n.nextElementSibling) holder.appendChild(n@COPY@);
  return within(holder);
}
"""


@pytest.mark.parametrize(
    ("lines", "found"),
    [
        (MOVED.replace("@COPY@", ""), "holder.appendChild(heading)"),
        (MOVED.replace("@COPY@", ".cloneNode(true)"), ""),
        ("box.querySelectorAll('select').forEach((s) => s.remove());", "s.remove()"),
        ("for (const s of box.querySelectorAll('select')) {\n    s.remove();\n  }", "s.remove()"),
        (
            (
                "const copy = box.cloneNode(true) as HTMLElement;\n"
                "  copy.querySelectorAll('select').forEach((s) => s.remove());"
            ),
            "",
        ),
        (
            (
                "const copy: HTMLElement = (await taskBox()).cloneNode(true) as HTMLElement;\n"
                "  for (const s of copy.querySelectorAll('select')) {\n    s.remove();\n  }"
            ),
            "",
        ),
        ("const at = document.createElement('div');\n  document.body.appendChild(at);", ""),
        ("const at = document.createElement('div');\n  at.remove();", ""),
        ("form.append('name', name);\n  row.classList.remove('done');", ""),
        ("document.body.innerHTML = '';", ""),
        ("// box.remove() would take it away\n  expect(1).toBe(2);", ""),
    ],
)
def test_a_test_takes_nothing_out_of_the_page(lines: str, found: str) -> None:
    """What it took is gone for the page too: no program passes the rest of the test."""
    text = f'import {{ test }} from "vitest";\ntest("f1 shows", () => {{\n  {lines}\n}});\n'
    said = [
        x
        for x in file_problems("acceptance/web/accept_f1.tsx", text, Limits(), feature="f1")
        if "out of the page" in x
    ]
    assert len(said) == bool(found) and all(f"`{found}`" in x for x in said), said
