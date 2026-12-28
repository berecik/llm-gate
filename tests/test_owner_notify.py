# SPDX-License-Identifier: AGPL-3.0-or-later
"""Owner notices and questions: the gateway spools spoken notices, asks closed
questions answered by voice or CLI, and keeps its manners (quiet hours,
repeats, length, secrets). Polish and English answers."""

from __future__ import annotations

import json
import re
import threading
import urllib.error
import urllib.request
from datetime import datetime
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from llm_gate.config import PACKAGE_DEFAULTS
from llm_gate.gateway import owner_doors
from llm_gate.gateway.server import Gateway, make_handler
from llm_gate.owner import cli as owner_cli
from llm_gate.owner import notify as n
from llm_gate.routing.model_router import ModelRouter

CONFIGS = PACKAGE_DEFAULTS
WAKE = re.compile("(asysten|assistant)")
OPTIONS = ["retry", "rollback", "wait"]
DAY = datetime(2026, 12, 23, 14, 0, 0)
NIGHT = datetime(2026, 12, 23, 23, 30, 0)


@pytest.fixture
def node(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A node with notices switched on: runtime, state and config under tmp."""
    cfg = tmp_path / "site"
    cfg.mkdir()
    (cfg / "notify.yaml").write_text("enabled: true\n", encoding="utf-8")
    monkeypatch.setenv("LLM_GATE_CONFIG_ROOT", f"{CONFIGS}:{cfg}")
    monkeypatch.setenv("LLM_GATE_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("LLM_GATE_STATE_DIR", str(tmp_path / "state"))
    (tmp_path / "run").mkdir()
    return tmp_path


def _spooled(node: Path) -> list[dict[str, Any]]:
    return [
        json.loads(f.read_text(encoding="utf-8"))
        for f in sorted((node / "run" / "announce").glob("*.json"))
    ]


def test_repo_default_is_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_GATE_CONFIG_ROOT", str(CONFIGS))
    monkeypatch.setenv("LLM_GATE_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("LLM_GATE_STATE_DIR", str(tmp_path / "state"))
    assert n.notify("Build finished", now=DAY) == {"status": "dropped", "reason": "disabled"}
    assert not (tmp_path / "run" / "announce").exists()
    assert owner_doors.advertised_tools() == []
    cfg = n.config()
    for part in ("interpreter", "answers"):
        assert cfg[part]["enabled"] is False
        # What the code assumes without a file is what the file says.
        assert cfg[part] == n._DEFAULTS[part]


def test_notice_is_spooled_in_the_current_language(node: Path) -> None:
    (node / "run" / "language").write_text("en", encoding="utf-8")
    assert (
        n.notify(key="proxy.node_down", params={"node": "laptop"}, kind="node", now=DAY)["status"]
        == "queued"
    )
    (node / "run" / "language").write_text("pl", encoding="utf-8")
    n.notify(key="proxy.node_up", params={"node": "laptop"}, kind="node", now=DAY)
    en, pl = _spooled(node)
    assert en["lang"] == "en" and "laptop stopped responding" in en["text"]
    assert pl["lang"] == "pl" and "laptop znowu odpowiada" in pl["text"]
    assert en["priority"] == "low"  # a node notice does not stop the radio


def test_text_is_capped_redacted_and_code_free(node: Path) -> None:
    secret = "sk-ant-api03-" + "A" * 40
    n.notify(f"Key {secret} leaked ```rm -rf /``` " + "word " * 200, now=DAY)
    text = _spooled(node)[0]["text"]
    assert secret not in text and "rm -rf" not in text and len(text) <= 300


def test_repeat_is_dropped_and_rate_is_limited(node: Path) -> None:
    assert n.notify("Build finished", now=DAY)["status"] == "queued"
    assert n.notify("Build finished", now=DAY) == {"status": "dropped", "reason": "duplicate"}
    for i in range(11):
        assert n.notify(f"Step {i} done", now=DAY)["status"] == "queued"
    assert n.notify("One too many", now=DAY) == {"status": "dropped", "reason": "rate"}
    # A failure is urgent: it is said all the same.
    assert n.notify("Tests failed", kind="failed", now=DAY)["status"] == "queued"
    (failed,) = [x for x in _spooled(node) if x["text"] == "Tests failed"]
    assert failed["priority"] == "high"


def test_quiet_hours_hold_then_summarise(node: Path) -> None:
    assert n.notify("Nightly index finished", kind="done", now=NIGHT) == {"status": "held"}
    assert n.notify("Tests failed", kind="failed", now=NIGHT)["status"] == "queued"
    assert len(_spooled(node)) == 1
    assert n.release_held(now=NIGHT) == 0
    assert n.release_held(now=DAY) == 1
    summary = _spooled(node)[-1]
    assert "Nightly index finished" in summary["text"] and summary["priority"] == "low"
    assert n.release_held(now=DAY) == 0


def test_question_lifecycle_cli_answer(node: Path) -> None:
    q = n.ask("Deploy the gateway now?", now=DAY)
    spoken = _spooled(node)[0]
    assert spoken["priority"] == "high" and "Deploy the gateway now?" in spoken["text"]
    assert n.pending_question(now=DAY.timestamp())["id"] == q["id"]
    assert n.answer(q["id"], "maybe", via="cli", now=DAY.timestamp()) == {
        "ok": False,
        "reason": "invalid",
    }
    assert n.answer(q["id"], "tak", via="cli", now=DAY.timestamp())["ok"]
    got = n.get_question(q["id"], DAY.timestamp())
    assert got["status"] == "answered" and got["answer"] == "yes" and got["via"] == "cli"
    assert n.answer(q["id"], "no", via="cli", now=DAY.timestamp())["reason"] == "answered"
    assert n.pending_question(now=DAY.timestamp()) is None


def test_question_expires_and_unknown_ids_are_refused(node: Path) -> None:
    q = n.ask("Continue?", timeout_s=60, now=DAY)
    assert n.get_question(q["id"], DAY.timestamp() + 61)["status"] == "expired"
    assert n.answer(q["id"], "yes", via="voice")["reason"] == "expired"
    assert n.get_question("../../etc") is None and n.get_question("zzzzzzzz") is None


def test_cli_only_question_refuses_a_voice_answer(node: Path) -> None:
    q = n.ask("Delete the old backups?", cli_only=True, now=DAY)
    assert "przy komputerze" in _spooled(node)[0]["text"]
    assert n.answer(q["id"], "yes", via="voice", now=DAY.timestamp()) == {
        "ok": False,
        "reason": "cli_only",
    }
    assert n.answer(q["id"], "yes", via="cli", now=DAY.timestamp())["ok"]


@pytest.mark.parametrize(
    ("options", "said", "expected"),
    [
        ([], "Tak.", "yes"),
        ([], "Asystencie, tak", "yes"),
        ([], "Yes", "yes"),
        ([], "Assistant, yes.", "yes"),
        ([], "Nie", "no"),
        ([], "no", None),  # in Polish it is "well"
        ([], "Później", n.LATER),
        ([], "not now", n.LATER),
        ([], "włącz radio", None),
        ([], "what time is it", None),
        ([], "", None),
        (OPTIONS, "opcja druga", "2"),
        (OPTIONS, "Asystencie, opcja 1", "1"),
        (OPTIONS, "option two", "2"),
        (OPTIONS, "number three", "3"),
        (OPTIONS, "wybieram opcję trzecią", "3"),
        (OPTIONS, "rollback", "2"),
        (OPTIONS, "opcja czwarta", None),
        (OPTIONS, "tak", None),
        (OPTIONS, "później", n.LATER),
    ],
)
def test_spoken_answers_pl_and_en(options: list[str], said: str, expected: str | None) -> None:
    assert n.classify_answer(said, {"options": options}, wake=WAKE) == expected


def test_wake_words_come_from_the_config(node: Path) -> None:
    assert n.classify_answer("Asystencie, tak", {"options": []}) is None  # none configured
    (node / "site" / "notify.yaml").write_text(
        "enabled: true\nquestions:\n  wake_words: [asysten]\n", encoding="utf-8"
    )
    assert n.classify_answer("Asystencie, tak", {"options": []}) == "yes"


def test_spool_and_language_file_can_be_moved(node: Path) -> None:
    (node / "site" / "notify.yaml").write_text(
        f"enabled: true\nspeak:\n  spool_dir: {node / 'spool'}\n  language_file: {node / 'lang'}\n",
        encoding="utf-8",
    )
    (node / "lang").write_text("en", encoding="utf-8")
    assert n.current_language() == "en"
    assert n.notify("Build finished", now=DAY)["status"] == "queued"
    assert [f.suffix for f in (node / "spool").iterdir()] == [".json"]


def test_option_answer_is_stored_as_its_text(node: Path) -> None:
    q = n.ask("The tests fail. What now?", ["retry", "rollback"], now=DAY)
    assert "Opcja 1: retry." in _spooled(node)[0]["text"]
    assert (
        n.answer(q["id"], "2", via="voice", now=DAY.timestamp())["question"]["answer"] == "rollback"
    )


# -- gateway doors -----------------------------------------------------------
def _post(url: str, body: Any, token: str | None = "s3cret") -> tuple[int, Any]:
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read() or b"null")


def _get(url: str) -> Any:
    req = urllib.request.Request(url, headers={"Authorization": "Bearer s3cret"})
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read())


@pytest.fixture
def served(node: Path) -> Any:
    gw = Gateway(ModelRouter({"routing": {"tasks": {}}}, backends={}), None)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(gw, "s3cret"))
    threading.Thread(target=srv.serve_forever, args=(0.01,), daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", node
    srv.shutdown()


def test_http_notify_and_ask(served: Any) -> None:
    url, _node = served
    with pytest.raises(urllib.error.HTTPError) as e:
        _post(f"{url}/v1/notify", {"text": "x"}, token=None)
    assert e.value.code == 401
    _s, res = _post(f"{url}/v1/notify", {"text": "Tests failed", "kind": "failed"})
    assert res["status"] == "queued"
    with pytest.raises(urllib.error.HTTPError) as e:
        _post(f"{url}/v1/notify", {"text": "x", "kind": "question"})
    assert e.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as e:
        _post(f"{url}/v1/ask", {"text": "Pick", "options": ["only one"]})
    assert e.value.code == 400
    _s, q = _post(f"{url}/v1/ask", {"text": "Deploy now?"})
    assert q["status"] == "open" and q["answer"] is None
    assert n.answer(q["id"], "no", via="cli")["ok"]
    assert _get(f"{url}/v1/ask/{q['id']}")["answer"] == "no"
    with pytest.raises(urllib.error.HTTPError) as e:
        _get(f"{url}/v1/ask/deadbeef")
    assert e.value.code == 404


def test_mcp_tools_listed_and_ask_waits_for_the_answer(served: Any) -> None:
    url, _node = served
    _s, raw = _post(f"{url}/mcp", {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    names = [t["name"] for t in raw["result"]["tools"]]
    assert names[-3:] == ["notify_owner", "ask_owner", "owner_answer"]

    def _answer_soon() -> None:
        for _ in range(50):
            q = n.pending_question()
            if q is not None:
                n.answer(q["id"], "yes", via="voice")
                return
            threading.Event().wait(0.1)

    threading.Thread(target=_answer_soon, daemon=True).start()
    _s, raw = _post(
        f"{url}/mcp",
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "ask_owner",
                "arguments": {"text": "Run the long test?", "wait_s": 5},
            },
        },
    )
    result = raw["result"]
    assert result["isError"] is False
    got = json.loads(result["content"][0]["text"])
    assert got["status"] == "answered" and got["answer"] == "yes" and got["via"] == "voice"
    _s, raw = _post(
        f"{url}/mcp",
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "notify_owner", "arguments": {"text": ""}},
        },
    )
    assert raw["result"]["isError"] is True


# -- CLI -----------------------------------------------------------------------
def test_cli_say_lang_questions_answer(node: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert owner_cli.main(["say", "Obiad", "gotowy"]) == 0
    said = _spooled(node)[0]
    assert said["text"] == "Obiad gotowy" and said["priority"] == "normal"
    assert owner_cli.main(["lang"]) == 0 and capsys.readouterr().out.split()[-1] == "pl"
    assert owner_cli.main(["lang", "en"]) == 0
    assert _spooled(node)[-1] == {"set_language": "en"}
    q = n.ask("Push the branch?")
    assert owner_cli.main(["questions"]) == 0
    assert q["id"] in capsys.readouterr().out
    assert owner_cli.main(["answer", q["id"], "maybe"]) == 1
    assert owner_cli.main(["answer", q["id"], "yes"]) == 0
    assert n.get_question(q["id"])["answer"] == "yes"
    assert owner_cli.main(["quiet", "on"]) == 0
    assert n.notify("Held by the switch", now=DAY) == {"status": "held"}
    assert owner_cli.main(["quiet", "off"]) == 0
