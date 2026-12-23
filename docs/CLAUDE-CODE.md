<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Claude Code on your own models

`llm-gate code --claude` starts the Claude Code you already have installed
(the `claude` command), pointed at the gate's Anthropic Messages door
(`/v1/messages`, [KNOWLEDGE.md](KNOWLEDGE.md) §4.3). Claude Code then runs on
your local coding models (`gateway.code_models`) instead of Anthropic's.

> **Not supported by Anthropic.** Claude Code's documentation does not support
> routing it to non-Claude models through any gateway
> (code.claude.com/docs/en/llm-gateway). It works in practice, but a Claude Code
> update can break it at any time. The launcher was last checked with
> **Claude Code 2.1.357** and warns when the installed version differs.

## 1. Use

```sh
llm-gate code --claude                         # an interactive session
llm-gate code --claude -p "explain main.py"    # any claude arguments pass through
llm-gate code --claude --check                 # prove the route, then exit
llm-gate code --claude --print-env             # names of the variables it sets/removes
llm-gate code --claude --gate http://gpu-box.lan:18100 -- --resume
```

Launcher options (`--gate`, `--check`, `--print-env`, `--help`) come first;
everything from the first other word, or after `--`, goes to `claude`
untouched. `llm-gate code --claude -- --help` shows Claude Code's own help.

Before it starts `claude`, the launcher:

1. **reads the token**: `LLM_GATE_TOKEN` (or the legacy `BLAZEN_GATEWAY_TOKEN`),
   else the same names in the file `token_file` of `agent.yaml` (`KEY=VALUE` lines, read
   as data — never run as shell; keep it `chmod 600`, the launcher warns
   otherwise);
2. **finds the gate**: `--gate URL`, else `LLM_GATE_URL`, else the list
   `gate_urls` of `agent.yaml` tried in order (the local address first, then
   fallbacks), else `http://127.0.0.1:<gateway.port>`. Each address gets an
   authenticated `GET /v1/models` with a short timeout; when none answers, the
   message lists every address and why it failed;
3. **asks the door** whether it maps the model names Claude Code will request
   (the names in `claude.models`, else one Claude name per family). The
   question is a request the door turns down after resolving the model, so no
   model runs. When nothing is mapped it says which key to set;
4. **compares `claude --version`** with the last tested version and warns
   when they differ;
5. **replaces itself with `claude`** (exec), with the environment below.

`--check` stops after step 3 and sends one tiny real request (a few tokens)
through the door, then prints the gate, the served model, the upstream server
that answered (`X-LLM-Gate-Upstream`), the token counts and the time. Exit code
0 when it worked, 1 when not; 2 for a usage or token problem, 3 when no gate
answers, 4 when the door maps nothing, 5 when `claude` is not installed.

## 2. What it sets, for the child only

Nothing is written to your shell, profile or Claude Code settings. Plain
`claude` keeps its normal login; **to go back, just run `claude`.**

| Variable | Value |
|---|---|
| `ANTHROPIC_BASE_URL` | the gate that answered |
| `ANTHROPIC_AUTH_TOKEN` | the gate token (sent as `Authorization: Bearer`) |
| `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC` | `1` (no telemetry, error reports, update checks) |
| `ANTHROPIC_MODEL` | `claude.models.main`, when set |
| `ANTHROPIC_DEFAULT_OPUS_MODEL` / `_SONNET_` / `_FABLE_` | `…models.opus` / `sonnet` / `fable` |
| `ANTHROPIC_DEFAULT_HAIKU_MODEL`, `ANTHROPIC_SMALL_FAST_MODEL` | `…models.haiku` (also the background model) |
| `CLAUDE_CODE_SUBAGENT_MODEL` | `…models.subagent` |
| `ANTHROPIC_CUSTOM_HEADERS` | your own lines, plus `X-LLM-Gate-Cloud: allow` when the project permits it |

**The cloud fallback.** When a code model on the gate has `cloud_fallback: true`,
Claude may answer (through your API key and budget) while no local server does.
The launcher allows it only when the project's class is `shareable` or listed in
`cascade.privacy.allow_cloud` ([CASCADE.md](CASCADE.md) §4), and not with
`--add-dir` or for a session that is continued (`--continue`, `--resume`,
`--from-pr`, `--fork-session`, `--session-id`, `--teleport`); otherwise it sends
nothing and removes such a line you had set. This is decided once, at the start:
the launcher does not see what the session reads later, so in a session of a
shareable project do not open files of other projects, and do not use `/add-dir`
or `/resume`.
A settings file with its own `ANTHROPIC_CUSTOM_HEADERS` may override this. The
variable needs Claude Code 2.1.227 or later.

`ANTHROPIC_AUTH_TOKEN` ranks above `ANTHROPIC_API_KEY`, `apiKeyHelper`,
`CLAUDE_CODE_OAUTH_TOKEN`, profiles and the subscription login in Claude Code's
authentication order (code.claude.com/docs/en/authentication, "Authentication
precedence"); only a cloud-provider switch ranks above it. So the launcher
**removes** from the child's environment every variable that would select a
paid account, another provider or another endpoint
(code.claude.com/docs/en/env-vars):

* `ANTHROPIC_API_KEY`, `CLAUDE_CODE_OAUTH_TOKEN`, `CLAUDE_CODE_OAUTH_REFRESH_TOKEN`,
  `CLAUDE_CODE_OAUTH_SCOPES`, `ANTHROPIC_PROFILE`, `ANTHROPIC_FEDERATION_RULE_ID`,
  `ANTHROPIC_ORGANIZATION_ID`, `ANTHROPIC_WORKSPACE_ID`;
* every `CLAUDE_CODE_USE_*` switch (Bedrock, Vertex, Foundry, Mantle, Claude
  Platform on AWS or Google Cloud, and any added later),
  `CLAUDE_CODE_PROVIDER_MANAGED_BY_HOST`;
* the provider endpoints and keys: `AWS_BEARER_TOKEN_BEDROCK`,
  `ANTHROPIC_BEDROCK_BASE_URL`, `ANTHROPIC_BEDROCK_MANTLE_BASE_URL`,
  `ANTHROPIC_AWS_BASE_URL`, `ANTHROPIC_AWS_API_KEY`, `ANTHROPIC_AWS_WORKSPACE_ID`,
  `ANTHROPIC_FOUNDRY_BASE_URL`, `ANTHROPIC_FOUNDRY_RESOURCE`,
  `ANTHROPIC_FOUNDRY_API_KEY`, `ANTHROPIC_FOUNDRY_AUTH_TOKEN`,
  `ANTHROPIC_GOOGLE_CLOUD_BASE_URL`, `ANTHROPIC_GOOGLE_CLOUD_PROJECT`,
  `ANTHROPIC_GOOGLE_CLOUD_WORKSPACE_ID`, `ANTHROPIC_VERTEX_BASE_URL`,
  `ANTHROPIC_VERTEX_PROJECT_ID`;
* the paid keys llm-gate itself reads: `OPENAI_API_KEY`, `CHAT_GPT_KEY`.

The token is never printed, logged or put on a command line; `--print-env`
prints variable names only.

**Not covered by the launcher:** Claude Code settings files can carry their own
`env` block and `apiKeyHelper`. A settings `env` entry for `ANTHROPIC_BASE_URL`
or a model variable may override what the launcher set; check with `/status`
inside the session if requests go somewhere unexpected.

## 3. Configuration (`agent.yaml`)

The launcher reads the same `agent.yaml` as the own agent
([CODING-AGENT.md](CODING-AGENT.md) §8), so where the gate is and how its
token is found is set once for both:

```yaml
gate_urls:                       # tried in order; empty = http://127.0.0.1:<llm.yaml gateway.port>
  - http://127.0.0.1:18100
  - http://gpu-box.lan:18100
token_file: ~/.config/llm-gate/gate.env   # KEY=VALUE, holds LLM_GATE_TOKEN; chmod 600
probe_timeout_s: 3               # per address and per door question
check_timeout_s: 300             # --check: a cold model may take this long
claude:
  command: claude                # the Claude Code executable (the cascade's `claude -p` too)
  models:                        # role → a name the door maps (or a served code model)
    main: gate-code
    haiku: gate-code-fast        # the small/fast model for background calls
```

The door's own mapping lives on the gate (`gateway.anthropic.models`, e.g.
`{"claude-haiku-*": gate-code-fast, "claude-*": gate-code}`). Either side is
enough: a served code model's own name always works, so `claude.models`
alone, pointing at `gate-code` and `gate-code-fast`, needs no gate change.

## 4. What works and what does not

* **Works** (checked with 2.1.357): reading, searching and editing files,
  running commands, multi-step tool use, streaming, thinking carried between
  turns.
* **The first request is slow.** Claude Code sends a long system prompt and
  tool list; on a cold model server the first answer waits for the whole
  prompt to be processed (tens of seconds or more). Later turns reuse the
  server's prompt cache and are much faster.
* **Background calls.** Claude Code makes small calls of its own (titles,
  summaries, classifiers) on its small/fast model, the `haiku` alias. Map that
  role (`claude.models.haiku` or a `claude-haiku-*` glob on the gate) to
  your fast local model; an unmapped name makes those calls fail with a 404
  (the launcher warns at start). They go to Anthropic only through the cloud
  fallback (§2).
* **Does not work:** images and binary documents (the local models read text;
  the door replaces them with a short note), web search and other server-side
  tools, Claude-account features (claude.ai connectors, `/schedule`, remote
  sessions), prompt caching controls, effort settings. Quality is that of your
  local model, not Claude's.

## 5. From an IDE

An IDE plugin that runs the `claude` command (the JetBrains plugin, for
example) inherits the environment of the IDE or of the command it is told to
run. Two ways:

* **A wrapper command.** Point the plugin's "Claude command" setting at a
  small script:

  ```sh
  #!/bin/sh
  exec llm-gate code --claude -- "$@"
  ```

  The plugin then gets the launcher's environment for its sessions, and only
  for them.
* **Start the IDE from the launcher's environment** is *not* recommended: every
  `claude` the IDE starts would then use the gate.

To go back to Claude in the IDE, point the plugin at plain `claude` again.

## 6. Updating the tested version

After a Claude Code update: run `llm-gate code --claude --check`, then a real
task on a scratch repository. When both work, set
`TESTED_CLAUDE_VERSION` in `src/llm_gate/agent/launcher.py` and the version at
the top of this file to the new `claude --version`.
