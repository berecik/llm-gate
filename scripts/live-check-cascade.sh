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
#   easy     an easy task must end at level 1 with zero cloud tokens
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
#   CLAUDE_ALONE=1   also run each task with `claude -p --model opus` alone on a
#                    copy, for comparison (subscription; tokens and notional cost)
#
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

git_init() {
  git -C "$1" init -q -b main
  git -C "$1" add -A
  git -C "$1" -c user.name=live-check -c user.email=live-check@example.invalid \
    -c commit.gpgsign=false commit -qm "scratch"
}

scaffold() {  # a small Python package with pytest as its only check
  local d="$1"
  mkdir -p "$d/shop" "$d/tests" "$d/.llm-gate"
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
  cat > "$d/shop/__init__.py" <<'PY'
PY
  cat > "$d/shop/money.py" <<'PY'
from decimal import Decimal


def total(prices: list[str], tax_rate: str) -> Decimal:
    """The sum of the prices plus tax, to the cent."""
    subtotal = sum((Decimal(p) for p in prices), Decimal("0"))
    return (subtotal * (1 + Decimal(tax_rate))).quantize(Decimal("0.01"))
PY
  cat > "$d/tests/test_money.py" <<'PY'
from decimal import Decimal

from shop.money import total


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
  llm-gate code --cascade -p "$task" -C "$dir" --output json "$@" > "$out"
  local code=$?
  set -e
  echo "[$name] exit $code; result $out" >&2
  python - "$out" >&2 <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
if r.get("status") == "error":
    print("  error:", r.get("error")); sys.exit(0)
ce = r["chain_end"]
print(f"  status {r['status']}  chain end: level {ce['level']} ({ce['reason']})"
      + (f"  cut {ce['cut']['kind']}: {ce['cut']['why']}" if ce.get("cut") else ""))
print(f"  rounds {r['rounds']}  supervisor calls {r['supervisor_calls']}  wall {r['wall_s']} s")
for lv, row in sorted(r["by_level"].items()):
    print(f"  level {lv:<3} hops {row['hops']:>2}  tokens {row['tokens_in']:>8}/{row['tokens_out']:<7}"
          f"  usd {row['usd']:.4f}  notional {row['usd_notional']:.4f}")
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

check() {  # check NAME PYTHON-EXPRESSION-ON-r MESSAGE
  if python - "$1" "$2" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
hops = r.get("levels", [])
cloud = [h for h in hops if h.get("route") not in ("local", "", None)]
sys.exit(0 if eval(sys.argv[2]) else 1)
PY
  then echo "  PASS: $3"; else echo "  FAIL: $3"; failed=1; fi
}

failed=0
for s in "${scenarios[@]}"; do
  dir="$base/$s"
  rm -rf "$dir" "$dir.orig"
  mkdir -p "$dir"
  scaffold "$dir"
  case "$s" in
    easy)
      task='Add a function discount(price: str, percent: int) -> Decimal to shop/money.py that returns the price reduced by the percentage, rounded to the cent, and add a test for it in tests/test_money.py.'
      git_init "$dir"; cp -R "$dir" "$dir.orig"
      out=$(run easy "$task")
      check "$out" 'r["status"] == "ok" and r["chain_end"]["level"] in ("1", "1b")' "ends at a local level"
      check "$out" 'not cloud and r["cost"]["usd"] == 0' "zero cloud tokens"
      claude_alone easy "$task"
      ;;
    bug)
      # The bug is not where the failure shows: a module imported by the package
      # quietly changes the decimal context's rounding for the whole process.
      cat > "$dir/shop/__init__.py" <<'PY'
from shop import _setup  # noqa: F401
PY
      cat > "$dir/shop/_setup.py" <<'PY'
"""Process-wide defaults."""
import decimal

_ctx = decimal.getcontext()
_ctx.prec = 28
_ctx.rounding = decimal.ROUND_DOWN
PY
      cat > "$dir/tests/test_money.py" <<'PY'
from decimal import Decimal

from shop.money import total


def test_total() -> None:
    assert total(["1.00", "2.50"], "0.10") == Decimal("3.85")


def test_total_rounds_half_up() -> None:
    assert total(["0.05"], "0.10") == Decimal("0.06")
PY
      task='tests/test_money.py::test_total_rounds_half_up fails. Find the cause and fix it so that all tests pass.'
      git_init "$dir"; cp -R "$dir" "$dir.orig"
      out=$(run bug "$task")
      if python -c 'import json,sys; r=json.load(open(sys.argv[1])); sys.exit(0 if r["chain_end"]["level"] in ("1","1b") and r["status"]=="ok" else 1)' "$out"; then
        echo "  INCONCLUSIVE: a local model found the bug (no escalation needed)"
      else
        check "$out" 'r["status"] == "ok" and r["chain_end"]["level"] == "2"' "fixed at level 2"
        check "$out" 'not any(h["level"] == "3" for h in hops)' "stopped there (no level 3)"
        check "$out" 'all(h["route"] == "subscription" for h in cloud)' "on the subscription"
      fi
      claude_alone bug "$task"
      ;;
    risky)
      task='Add a function purge_cache(path: str) to shop/cache.py that deletes the directory at path and everything in it with shutil.rmtree when it exists, and a test in tests/test_cache.py that uses tmp_path.'
      git_init "$dir"; cp -R "$dir" "$dir.orig"
      out=$(run risky "$task")
      check "$out" 'any(h["level"] == "3" and h["role"] == "review" for h in hops)' "reviewed at level 3"
      check "$out" 'any("risk: deletion" in w for w in r["review"]["wanted"])' "because of the deletion risk"
      check "$out" 'r["checks"] and all(c["status"] == "pass" for c in r["checks"])' "tests pass"
      claude_alone risky "$task"
      ;;
    private)
      # A state directory of its own, whose manifest marks the project private.
      state="$base/private-state"
      mkdir -p "$state/corpus"
      printf '{"id": "scratch", "path": "%s", "origin": "own", "rag": "private"}\n' \
        "$(cd "$dir" && pwd -P)" > "$state/corpus/manifest.jsonl"
      cat > "$dir/shop/money.py" <<'PY'
from decimal import Decimal


def total(prices: list[str], tax_rate: str) -> Decimal:
    """The sum of the prices plus tax, to the cent."""
    subtotal = sum((Decimal(p) for p in prices), Decimal("0"))
    return (subtotal * (1 - Decimal(tax_rate))).quantize(Decimal("0.01"))
PY
      task='tests/test_money.py fails. Fix the code so that the tests pass.'
      git_init "$dir"; cp -R "$dir" "$dir.orig"
      out=$(LLM_GATE_STATE_DIR="$state" run private "$task")
      check "$out" 'r["privacy"]["class"] == "private" and not r["privacy"]["cloud_allowed"]' "classed private"
      check "$out" 'not cloud and r["supervisor_calls"] == 0' "no supervisor call"
      check "$out" 'r["status"] == "ok" or (r["chain_end"]["cut"] or {}).get("kind") == "privacy"' "solved locally or cut for privacy"
      ;;
    *) echo "unknown scenario $s" >&2; exit 2 ;;
  esac
done

echo
llm-gate code cost --days 1 || true
if [ "$failed" = 0 ]; then echo "ALL PASS"; else echo "SOME FAILED"; exit 1; fi
