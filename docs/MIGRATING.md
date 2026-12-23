# Compatibility with the earlier embedded version

llm-gate was split out of a larger project, where it lived inside a voice
assistant's package and used `BLAZEN_*` names. An installation of that version
keeps working with these rules.

## Environment variables

`llm_gate.env.get("X")` reads `LLM_GATE_X`, then `BLAZEN_X`. A few variables
had other old names, still read as a fallback:

| New | Also read |
|---|---|
| `LLM_GATE_TOKEN` | `BLAZEN_GATEWAY_TOKEN` |
| `LLM_GATE_OLLAMA_URL` | `BLAZEN_LLM_OLLAMA_URL` |
| `LLM_GATE_OLLAMA_MODEL` | `BLAZEN_LLM_OLLAMA_MODEL` |
| `LLM_GATE_OLLAMA_KEEP_ALIVE` | `BLAZEN_LLM_KEEP_ALIVE` |
| `LLM_GATE_STATE_DIR` | the parent directory of `BLAZEN_DATA_DIR` |
| `LLM_GATE_CONFIG_ROOT`, `_RUNTIME_DIR`, `_MESH`, `_NODE`, `_HOST`, `_MODELS_DIR`, `_CLAUDE_MODEL`, `_CLAUDE_EFFORT`, `_LLM_MODEL` | `BLAZEN_` + the same suffix |

## Files

| What | Old location | New default | To keep the old one |
|---|---|---|---|
| Site config | `/etc/blazen`, `~/.config/blazen` | `/etc/llm-gate`, `~/.config/llm-gate` | `LLM_GATE_CONFIG_ROOT=<defaults>:/etc/blazen:~/.config/blazen` (the defaults directory is `python -c 'import llm_gate.config as c; print(c.PACKAGE_DEFAULTS)'`) |
| Mesh | `/etc/blazen/mesh.yaml` | `/etc/llm-gate/mesh.yaml` | `LLM_GATE_MESH` |
| Knowledge store, spend ledger, notices | `~/.local/share/blazen/{rag,cloud-spend.jsonl,proxy}` | `~/.local/share/llm-gate/…` | `LLM_GATE_STATE_DIR=~/.local/share/blazen` (or keep `BLAZEN_DATA_DIR`) |
| Evaluation harness data (lock, task sets, runs) | `eval/` in the old state directory | `<state>/eval` | `LLM_GATE_EVAL_DIR`, or the state rule above; `BLAZEN_EVAL_DIR`, `BLAZEN_EVAL_WORK` are read too |
| Notice spool, language file | `$XDG_RUNTIME_DIR/blazen/{announce,language}` | `$XDG_RUNTIME_DIR/llm-gate/…` | `LLM_GATE_RUNTIME_DIR` or `notify.yaml speak.*` |

The store format is unchanged; an existing `rag.db` and its vectors are reused
without re-embedding.

## Names that changed

| Old | New |
|---|---|
| the gateway module | `llm-gate` (or `python -m llm_gate.gateway`) |
| the knowledge CLI | `llm-gate-rag` (or `python -m llm_gate.knowledge`) |
| the owner CLI | `llm-gate-owner` (or `python -m llm_gate.owner`) |
| the evaluation harness module | `llm-gate-eval` (or `python -m llm_gate.eval`); site model names go into `eval.models` |
| site-specific served model names | `gate-command`, `gate-chat`, `gate-rag` by default; set `gateway.models` to keep yours |
| response headers `X-Blazen-Upstream`, `X-Blazen-Passages` | `X-LLM-Gate-Upstream`, `X-LLM-Gate-Passages` |
| Ollama model family `blazen`, MCP server name | `llm-gate`, `llm-gate-knowledge` |
| built-in transcript sources | any source with `format: transcripts` |
| hard-coded system-snapshot units and report directories | `units`, `report_dirs`, `private_dirs` on the `system` source |
| hard-coded wake word in voice answers | `notify.yaml questions.wake_words` |
| hidden-thinking signature prefix `blazen-local:` (Anthropic door) | `llm-gate:`; the old prefix is still read on input, so a conversation started before the switch keeps its reasoning |
