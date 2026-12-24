#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Live check of the cascade (`llm-gate code --cascade`) against a running gate
# and the installed Claude Code. Sends real requests to the gate's local
# models and, in scenarios 2 and 3, real `claude -p` calls on your
# subscription (no API key is used unless agent.yaml says cascade.api_backup).
#
#   scripts/live-check-cascade.sh [SCRATCH_DIR] [SCENARIO…]
#
# Scenarios (all by default):
#   easy     an easy task must end at level 1 with zero cloud tokens (run with
#            --local-only: a change that wants a review fails the scenario)
#   bug      a planted bug the local models should not find must reach level 2
#            and stop there (if a local model does find it, the scenario is
#            reported as inconclusive, not failed)
#   risky    a change touching a risk area (file deletion) must be reviewed at
#            level 3 although its tests pass
#   private  a project marked private in the manifest must stay local: no
#            supervisor hop at all, the chain cut with kind "privacy"
#
# Environment:
#   LLM_GATE_TOKEN   the gate's token (or token_file in agent.yaml)
#   LLM_GATE_URL     the gate (default: gate_urls in agent.yaml)
#   FAST_MODEL       the level-1 model as your gate serves it (default:
#                    cascade.models.fast in agent.yaml)
#   DEEP_MODEL       the level-1b model (default: cascade.models.deep)
#   CLAUDE_ALONE=1   also run each task with `claude -p --model opus` alone on a
#                    copy, for comparison (subscription; tokens and notional cost)
#
# Every assertion needs real work: the result's diff is applied to a fresh copy
# of the project and its tests must pass there, and a level counts only when
# its model answered with tokens. A run in which nothing ran fails.
# Every run's JSON result is kept next to the scratch directory; the cost table
# (`llm-gate code cost`) is printed at the end.
set -euo pipefail

base="${1:-$(mktemp -d -t llm-gate-cascade-XXXXXX)}"
shift || true
scenarios=("$@")
[ ${#scenarios[@]} -eq 0 ] && scenarios=(easy bug risky private)
mkdir -p "$base"
gate_bin="$(command -v llm-gate)" || { echo "llm-gate is not on PATH" >&2; exit 2; }
PATH="$(dirname "$gate_bin"):$PATH"
export PATH
python -c "import pytest" 2>/dev/null || { echo "pytest missing next to llm-gate" >&2; exit 2; }
model_args=()
[ -n "${FAST_MODEL:-}" ] && model_args+=(-m "$FAST_MODEL")
[ -n "${DEEP_MODEL:-}" ] && model_args+=(--deep-model "$DEEP_MODEL")

git_init() {
  git -C "$1" init -q -b main
  git -C "$1" add -A
  git -C "$1" -c user.name=live-check -c user.email=live-check@example.invalid \
    -c commit.gpgsign=false commit -qm "scratch"
}

scaffold() {  # a small Python package with pytest as its only check, in a domain
  # that touches no review risk area (see docs/CASCADE.md §2)
  local d="$1"
  mkdir -p "$d/measure" "$d/tests" "$d/.llm-gate"
  cat > "$d/pyproject.toml" <<'PY'
[tool.pytest.ini_options]
pythonpath = ["."]
PY
  cat > "$d/.llm-gate/checks.yaml" <<'YML'
checks:
  - name: tests
    command: python -m pytest -q
    timeout_s: 300
YML
  cat > "$d/measure/__init__.py" <<'PY'
PY
  cat > "$d/measure/lengths.py" <<'PY'
from decimal import Decimal


def total(parts: list[str], margin: str) -> Decimal:
    """The sum of the lengths plus a margin (a fraction), to the hundredth."""
    subtotal = sum((Decimal(p) for p in parts), Decimal("0"))
    return (subtotal * (1 + Decimal(margin))).quantize(Decimal("0.01"))
PY
  cat > "$d/tests/test_lengths.py" <<'PY'
from decimal import Decimal

from measure.lengths import total


def test_total() -> None:
    assert total(["1.00", "2.50"], "0.10") == Decimal("3.85")
PY
}

run() {  # run NAME TASK [extra args…] → the JSON result file
  local name="$1" task="$2"
  shift 2
  local dir="$base/$name"
  local out="$base/$name.result.json"
  set +e
  # some of these projects start with a failing test on purpose
  llm-gate code --cascade --fix-baseline -p "$task" -C "$dir" --output json ${model_args[@]+"${model_args[@]}"} "$@" > "$out"
  local code=$?
  set -e
  echo "[$name] exit $code; result $out" >&2
  python - "$out" >&2 <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
if "chain_end" not in r:
    print("  error:", r.get("error")); sys.exit(0)
ce = r["chain_end"]
print(f"  status {r['status']}  chain end: level {ce['level']} ({ce['reason']})"
      + (f"  cut {ce['cut']['kind']}: {ce['cut']['why']}" if ce.get("cut") else ""))
print(f"  rounds {r['rounds']}  supervisor calls {r['supervisor_calls']}  wall {r['wall_s']} s")
for lv, row in sorted(r["by_level"].items()):
    print(f"  level {lv:<3} hops {row['hops']:>2}  tokens {row['tokens_in']:>8}/{row['tokens_out']:<7}"
          f"  usd {row['usd']:.4f}  notional {row['usd_notional']:.4f}")
for h in r.get("levels", []):
    print(f"  hop {h['level']:<3} {h['role']:<7} {h['route']:<12} {h['model'] or '-':<24}"
          f" {h['verdict']:<12} tokens {h['tokens_in']}/{h['tokens_out']}  {h['seconds']} s"
          f"  notional ${h.get('usd_notional', 0):.4f}")
if r.get("error"):
    print("  error:", r["error"])
for n in r.get("notices", []):
    print("  notice:", n)
PY
  echo "$out"
}

claude_alone() {  # the same task with Claude Code alone, on a copy
  [ "${CLAUDE_ALONE:-0}" = 1 ] || return 0
  local name="$1" task="$2" copy="$base/$1.claude-alone"
  rm -rf "$copy"
  cp -R "$base/$name.orig" "$copy"
  ( cd "$copy" && env -u ANTHROPIC_API_KEY -u ANTHROPIC_BASE_URL -u ANTHROPIC_AUTH_TOKEN \
      claude -p "$task" --model opus --output-format json --permission-mode acceptEdits \
      --allowedTools "Bash(python -m pytest *)" --max-turns 40 ) > "$copy.json" || true
  python - "$copy.json" >&2 <<'PY'
import json, sys
try:
    r = json.load(open(sys.argv[1]))
except Exception as e:  # noqa: BLE001
    print("  claude alone: no JSON", e); sys.exit(0)
u = r.get("usage") or {}
print(f"  claude alone: error={r.get('is_error')} tokens in "
      f"{u.get('input_tokens', 0) + u.get('cache_read_input_tokens', 0)} out "
      f"{u.get('output_tokens', 0)} notional ${r.get('total_cost_usd', 0):.4f}")
PY
  ( cd "$copy" && python -m pytest -q >/dev/null 2>&1 ) && echo "  claude alone: tests pass" \
    || echo "  claude alone: tests FAIL"
}

check() {  # check RESULT PYTHON-EXPRESSION-ON-r MESSAGE
  # Names for the expression: r (the result), hops (every hop), cloud (supervisor
  # hops), worked (local worker hops whose model answered with tokens),
  # answered (supervisor hops that came back with tokens and a verdict),
  # verified (True when the result's diff makes the tests pass on a fresh copy).
  local verified=0
  [ -f "$1.verified" ] && verified=1
  if python - "$1" "$2" "$verified" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
hops = r.get("levels", [])
cloud = [h for h in hops if h.get("route") not in ("local", "", None)]
worked = [h for h in hops if h.get("role") == "worker" and h.get("verdict") != "unavailable"
          and int(h.get("tokens_out") or 0) > 0]
answered = [h for h in cloud if int(h.get("tokens_out") or 0) > 0
            and h.get("verdict") in ("approve", "changes", "fixed", "plan")]
verified = sys.argv[3] == "1"
sys.exit(0 if eval(sys.argv[2]) else 1)
PY
  then echo "  PASS: $3"; else echo "  FAIL: $3"; failed=1; fi
}

verify() {  # verify NAME RESULT: apply the result's diff to a fresh copy, run its tests
  local name="$1" out="$2" copy="$base/$1.applied"
  rm -rf "$copy" "$out.verified"
  cp -R "$base/$name.orig" "$copy"
  python -c 'import json,sys; sys.stdout.write(json.load(open(sys.argv[1])).get("diff") or "")' \
    "$out" > "$copy.diff"
  if [ ! -s "$copy.diff" ]; then echo "  (the result has no diff)"; return 0; fi
  if ! git -C "$copy" apply --whitespace=nowarn "$copy.diff"; then
    echo "  (the result's diff does not apply)"; return 0
  fi
  if ( cd "$copy" && python -m pytest -q >"$copy.pytest.txt" 2>&1 ); then
    touch "$out.verified"
    echo "  tests on the applied diff: $(tail -n 1 "$copy.pytest.txt")"
  else
    echo "  tests on the applied diff FAIL: $(tail -n 1 "$copy.pytest.txt")"
  fi
}

real_local() {  # the assertions every locally solved run must meet
  check "$1" 'verified' "the task's tests pass with the result's diff applied"
  check "$1" 'bool(r.get("diff", "").strip()) and r["files_changed"]' "the diff is non-empty"
  check "$1" 'bool(worked)' "a local level answered with tokens > 0"
  python -c 'import json,sys; r=json.load(open(sys.argv[1])); print("  answered by:", r.get("model") or "(no model)")' "$1"
}

failed=0
for s in "${scenarios[@]}"; do
  dir="$base/$s"
  rm -rf "$dir" "$dir.orig"
  mkdir -p "$dir"
  scaffold "$dir"
  case "$s" in
    easy)
      task='Add a function shrink(length: str, percent: int) -> Decimal to measure/lengths.py that returns the length reduced by the percentage, rounded to the hundredth, and add a test for it in tests/test_lengths.py.'
      git_init "$dir"; cp -R "$dir" "$dir.orig"
      out=$(run easy "$task" --local-only)
      verify easy "$out"
      check "$out" 'r["status"] == "ok" and r["chain_end"]["level"] in ("1", "1b")' "ends at a local level"
      real_local "$out"
      check "$out" 'not cloud and r["cost"]["usd"] == 0' "zero cloud tokens"
      claude_alone easy "$task"
      ;;
    bug)
      # The bug is not where the failure shows: a module imported by the package
      # quietly changes the decimal context's rounding for the whole process.
      # (Not in __init__.py: a change there is a public_interface review trigger.)
      cat > "$dir/measure/lengths.py" <<'PY'
from decimal import Decimal

from measure import _setup  # noqa: F401


def total(parts: list[str], margin: str) -> Decimal:
    """The sum of the lengths plus a margin (a fraction), to the hundredth."""
    subtotal = sum((Decimal(p) for p in parts), Decimal("0"))
    return (subtotal * (1 + Decimal(margin))).quantize(Decimal("0.01"))
PY
      cat > "$dir/measure/_setup.py" <<'PY'
"""Process-wide defaults."""
import decimal

_ctx = decimal.getcontext()
_ctx.prec = 28
_ctx.rounding = decimal.ROUND_DOWN
PY
      cat > "$dir/tests/test_lengths.py" <<'PY'
from decimal import Decimal

from measure.lengths import total


def test_total() -> None:
    assert total(["1.00", "2.50"], "0.10") == Decimal("3.85")


def test_total_rounds_half_up() -> None:
    assert total(["0.05"], "0.10") == Decimal("0.06")
PY
      task='tests/test_lengths.py::test_total_rounds_half_up fails. Find the cause and fix it so that all tests pass.'
      git_init "$dir"; cp -R "$dir" "$dir.orig"
      out=$(run bug "$task")
      verify bug "$out"
      if python -c 'import json,sys; r=json.load(open(sys.argv[1])); sys.exit(0 if r["chain_end"]["level"] in ("1","1b") and r["status"]=="ok" else 1)' "$out"; then
        echo "  INCONCLUSIVE: a local model found the bug (no escalation needed)"
        real_local "$out"
      else
        check "$out" 'r["status"] == "ok" and r["chain_end"]["level"] == "2"' "fixed at level 2"
        check "$out" 'verified' "the task's tests pass with the result's diff applied"
        check "$out" 'bool(r.get("diff", "").strip())' "the diff is non-empty"
        check "$out" 'bool(worked)' "the local levels tried first (tokens > 0)"
        check "$out" 'any(h["level"] == "2" for h in answered)' "level 2 answered (tokens > 0, a verdict)"
        check "$out" 'not any(h["level"] == "3" for h in hops)' "stopped there (no level 3)"
        check "$out" 'cloud and all(h["route"] == "subscription" for h in cloud)' "on the subscription"
      fi
      claude_alone bug "$task"
      ;;
    risky)
      task='Add a function purge_cache(path: str) to measure/cache.py that deletes the directory at path and everything in it with shutil.rmtree when it exists, and a test in tests/test_cache.py that uses tmp_path.'
      git_init "$dir"; cp -R "$dir" "$dir.orig"
      out=$(run risky "$task")
      verify risky "$out"
      check "$out" 'r["status"] == "ok"' "status ok"
      check "$out" 'any(h["level"] == "3" and h["role"] == "review" for h in answered)' "reviewed at level 3 (tokens > 0, a verdict)"
      check "$out" 'any("risk: deletion" in w for w in r["review"]["wanted"])' "because of the deletion risk"
      check "$out" 'r["checks"] and all(c["status"] == "pass" for c in r["checks"])' "the checks pass in the result"
      real_local "$out"
      claude_alone risky "$task"
      ;;
    private)
      # A state directory of its own, whose manifest marks the project private.
      state="$base/private-state"
      mkdir -p "$state/corpus"
      printf '{"id": "scratch", "path": "%s", "origin": "own", "rag": "private"}\n' \
        "$(cd "$dir" && pwd -P)" > "$state/corpus/manifest.jsonl"
      cat > "$dir/measure/lengths.py" <<'PY'
from decimal import Decimal


def total(parts: list[str], margin: str) -> Decimal:
    """The sum of the lengths plus a margin (a fraction), to the hundredth."""
    subtotal = sum((Decimal(p) for p in parts), Decimal("0"))
    return (subtotal * (1 - Decimal(margin))).quantize(Decimal("0.01"))
PY
      task='tests/test_lengths.py fails. Fix the code so that the tests pass.'
      git_init "$dir"; cp -R "$dir" "$dir.orig"
      out=$(LLM_GATE_STATE_DIR="$state" run private "$task")
      check "$out" 'r["privacy"]["class"] == "private" and not r["privacy"]["cloud_allowed"]' "classed private"
      check "$out" 'not cloud and r["supervisor_calls"] == 0' "no supervisor call"
      verify private "$out"
      check "$out" 'r["status"] == "ok" and r["chain_end"]["level"] in ("1", "1b")' "solved at a local level"
      real_local "$out"
      ;;
    *) echo "unknown scenario $s" >&2; exit 2 ;;
  esac
done

echo
llm-gate code cost --days 1 || true
if [ "$failed" = 0 ]; then echo "ALL PASS"; else echo "SOME FAILED"; exit 1; fi
