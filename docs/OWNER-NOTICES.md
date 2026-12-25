# Notices and questions for the owner

Coding agents behind the gateway, scripts and the `llm-gate-owner` command can
send the owner short **notices** ("the build failed", "the laptop stopped
responding") and ask closed **questions** answered by voice or at the computer.
llm-gate does not speak by itself: it writes each notice into a **spool
directory**, and a voice assistant (or any program) that watches the spool
says it aloud. Without such a program the notices are still kept in a history
file and the questions can be answered from the command line.

Off by default (`notify.yaml enabled: false`): nothing is queued and the MCP
tools are not listed until you switch it on.

## 1. Files — the interface

| Piece | Where |
|---|---|
| Spool (one JSON file per thing to say) | `notify.yaml speak.spool_dir`, default `<runtime>/announce/` |
| Current language (`pl` or `en`, one line) | `notify.yaml speak.language_file`, default `<runtime>/language` |
| Questions | `<state>/proxy/questions/<id>.json` |
| History | `<state>/proxy/notices.jsonl` |
| Held during quiet hours | `<state>/proxy/held/` |
| "Quiet" switch | `<state>/proxy/quiet-on` (exists = on) |

`<runtime>` is `LLM_GATE_RUNTIME_DIR`, else `$XDG_RUNTIME_DIR/llm-gate`;
`<state>` is `LLM_GATE_STATE_DIR`, else `~/.local/share/llm-gate`.

A spool file is written under a temporary name and renamed to
`ntf-<ms>-<random>.json`, so a watcher globbing `*.json` never sees half a
file. Its content is one of:

```json
{"text": "Build finished.", "lang": "en", "priority": "low", "kind": "done", "source": "mcp"}
{"set_language": "en"}
```

A watcher should speak `text` in `lang`, honour `priority` (`low` waits while
media plays, `normal` may interrupt it like an announcement, `high` speaks at
once), delete the file, and keep the language file up to date. To accept voice
answers it calls `llm_gate.owner.notify.pending_question()`,
`classify_answer(transcript, question)` and `answer(id, choice, via="voice")`.

## 2. Notices

A notice has a `kind` (`info`, `done`, `failed`, `escalated`, `budget`, `node`)
and a priority. Without an explicit priority, `failed` and questions are
`high`; everything else is `low`.

- **low**: held during quiet hours and given as one summary afterwards; counted
  against the hourly limit.
- **normal**: may interrupt playing media; still held at night and
  rate-limited.
- **high**: queued at once, day or night.

A named client of the gateway ([CLIENTS.md](CLIENTS.md)) is never above **normal**, is named in
what is said, and has an hourly number of its own that does not count against `rate.max_per_hour`.
In the summary after quiet hours, which reads out the last three, yours come last.

The same sentence within `dedupe_s` is dropped. Text is cut to `max_chars`,
code blocks are removed and secrets are redacted before it is stored or spoken:
it is said aloud in a room. Built-in phrases (`phrases.yaml`, `proxy.*`, Polish
and English) are used in the current language; free text from an agent is used
as written.

## 3. Questions

A question is yes / no, or two to four options. It stays open until answered
or until `questions.timeout_s`; the asker then sees `expired`. **An unanswered
question is never consent.**

| Answer | By voice (through a watcher) | At the computer |
|---|---|---|
| yes / no | "tak" / "nie" — "yes" / "no" | `llm-gate-owner answer <id> yes` |
| an option | "opcja druga" — "option two" | `llm-gate-owner answer <id> 2` |
| not now | "później" — "later" | (leave it) |

`questions.wake_words` lists wake words to ignore in a spoken answer (regular
expressions matched inside each word). A question asked with `cli_only: true`
(anything destructive or that spends money) is read aloud but can be answered
only with `llm-gate-owner answer`.

`pending_question()` gives the oldest open question, those of named clients only when there is no
other. `source` is `client:NAME` for them. Such a client has one open question at a time, for at
most 300 seconds, and it is not said aloud in quiet hours.

## 4. Doors on the gateway

Bearer token, like every other route.

| Door | Body | Result |
|---|---|---|
| `POST /v1/notify` | `{"text", "kind"?, "priority"?}` | `{"status": "queued" \| "held" \| "dropped"}` |
| `POST /v1/ask` | `{"text", "options"?, "cli_only"?, "wait_s"?, "timeout_s"?}` | the question, with `status` and `answer` |
| `GET /v1/ask/<id>` | | the question |
| MCP `notify_owner`, `ask_owner`, `owner_answer` | same fields | same, as JSON text |

`ask_owner` waits up to `wait_s` (default 120 s, at most 280 s); if the status
is still `open`, call `owner_answer` later.

## 5. The `llm-gate-owner` command

```
llm-gate-owner say "Build finished"     queue now, in the current language
llm-gate-owner lang                     show the language
llm-gate-owner lang en | pl             ask the watcher to switch it
llm-gate-owner questions [--all]        open questions
llm-gate-owner answer <id> <choice>     yes / no, an option number or its text
llm-gate-owner notices [-n 20]          what was said, held or dropped
llm-gate-owner quiet on | off           hold low and normal notices until switched off
```

To hear Claude Code itself, call it from a hook, for example a `Notification`
hook running `llm-gate-owner say --priority normal "Claude Code is waiting"`.

## 6. Privacy

Notices and questions are local: text goes from the caller to files on the
machine and to whatever watches the spool. The caller may be on another machine: a
background job hands its notice to its gate when notices are off where it runs. No model is
called. What an agent
chooses to say may be spoken in a room, so the tool descriptions tell agents:
no code, no secrets, no file contents. The notice of a [job in the
background](JOBS.md) names the task only for a project of class `shareable`, and to a gate on
another machine it does not name any other project.
