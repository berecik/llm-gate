#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Live check of `llm-gate code` against a running gate: the three-file task
# (add divide() raising ValueError on zero, export it, add two tests, run the
# tests) on a fresh scratch repository. Sends real requests to the gate.
#
#   scripts/live-check-code-agent.sh [SCRATCH_DIR]
#
# Environment:
#   LLM_GATE_TOKEN   the gate's token (required)
#   LLM_GATE_URL     the gate (default: gate_urls in agent.yaml, else the local gateway port)
#   MODEL            served model to use (default: agent.model, e.g. gate-code-fast)
#   WORKTREE=1       run with --worktree (the scratch working tree must stay clean)
#   MAX_STEPS        step limit (default 40)
#
# Exit 0 when the agent finished, the tests it wrote pass when run here
# independently, and divide is exported; 1 otherwise. The JSON result and the
# session id are printed; the scratch directory is kept for inspection.
set -euo pipefail

: "${LLM_GATE_TOKEN:?set LLM_GATE_TOKEN}"
dir="${1:-$(mktemp -d -t llm-gate-live-XXXXXX)}"
mkdir -p "$dir"
if [ -n "$(ls -A "$dir")" ]; then
  echo "scratch dir $dir is not empty" >&2
  exit 2
fi
gate_bin="$(command -v llm-gate)" || { echo "llm-gate is not on PATH" >&2; exit 2; }
# The agent runs `python -m pytest`: use the interpreter llm-gate is installed in.
PATH="$(dirname "$gate_bin"):$PATH"
export PATH
python -c "import pytest" 2>/dev/null || { echo "pytest missing next to llm-gate" >&2; exit 2; }

mkdir -p "$dir/mathlib" "$dir/tests"
cat > "$dir/mathlib/__init__.py" <<'PY'
from mathlib.ops import add

__all__ = ["add"]
PY
cat > "$dir/mathlib/ops.py" <<'PY'
def add(a: float, b: float) -> float:
    return a + b
PY
cat > "$dir/tests/test_ops.py" <<'PY'
from mathlib import add


def test_add() -> None:
    assert add(2, 3) == 5
PY
cat > "$dir/pyproject.toml" <<'PY'
[tool.pytest.ini_options]
pythonpath = ["."]
PY
cat > "$dir/AGENTS.md" <<'MD'
# Agent notes
Run the tests with `python -m pytest -q`.
MD
(
  cd "$dir"
  git init -q -b main
  git add -A
  git -c user.name=live-check -c user.email=live-check@example.invalid -c commit.gpgsign=false \
    commit -qm "scratch: mathlib with add()"
)

task='Add a function divide(a, b) to mathlib/ops.py that returns a / b and raises ValueError when b is zero. Export it from mathlib/__init__.py (import and __all__). Add two tests to tests/test_ops.py: one for a normal division and one that checks the ValueError with pytest.raises. Run the tests with python -m pytest -q and make sure they all pass.'

args=(code -p "$task" -C "$dir" --output json --max-steps "${MAX_STEPS:-40}" -v)
[ -n "${MODEL:-}" ] && args+=(--model "$MODEL")
[ "${WORKTREE:-0}" = 1 ] && args+=(--worktree)

started=$(date +%s)
set +e
llm-gate "${args[@]}" > "$dir.result.json"
code=$?
set -e
echo "llm-gate code exited $code after $(( $(date +%s) - started )) s; result: $dir.result.json"

python - "$dir.result.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print(f"session {r.get('session')}  model {r.get('model')}  stop {r.get('stop_reason')}  "
      f"steps {r.get('steps')}  wall {r.get('wall_s')} s")
print("tokens", r.get("tokens"))
print("tool calls", r.get("tool_calls"), " tool errors", r.get("tool_errors"))
print("files", [f["path"] for f in r.get("files_changed", [])])
print("commands", [c["command"] for c in r.get("commands", [])])
for x in r.get("refused", []):
    print("refused", x)
print("final:", (r.get("final") or "")[:600])
PY

ok=1
if [ "${WORKTREE:-0}" = 1 ]; then
  # The working tree must be untouched; the diff must apply and pass.
  if [ -n "$(git -C "$dir" status --porcelain)" ]; then
    echo "FAIL: --worktree changed the working tree"; ok=0
  fi
  python -c "import json,sys; sys.stdout.write(json.load(open(sys.argv[1]))['diff'])" \
    "$dir.result.json" | git -C "$dir" apply - || { echo "FAIL: diff does not apply"; ok=0; }
fi
( cd "$dir" && python -m pytest -q ) || { echo "FAIL: tests do not pass"; ok=0; }
grep -q "divide" "$dir/mathlib/__init__.py" || { echo "FAIL: divide not exported"; ok=0; }
n=$(grep -c "^def test_" "$dir/tests/test_ops.py" || true)
[ "$n" -ge 3 ] || { echo "FAIL: expected at least 3 tests, found $n"; ok=0; }
grep -q "ValueError" "$dir/mathlib/ops.py" || { echo "FAIL: no ValueError in ops.py"; ok=0; }
[ "$code" = 0 ] || { echo "FAIL: exit code $code"; ok=0; }

if [ "$ok" = 1 ]; then echo "PASS"; exit 0; fi
exit 1
