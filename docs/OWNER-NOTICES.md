# Notices and questions for the owner

Coding agents behind the gateway, scripts and the `llm-gate-owner` command can
send the owner short **notices** ("the build failed", "the laptop stopped
responding") and ask **questions** answered by voice or at the computer: yes or no, one of a
few options, a number, a date, a short text.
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
| When the last 100 items were said | `<state>/proxy/spoken.json` |
| Notices that a model words at the moment | `<state>/proxy/pending/`; files that cannot be read go to `pending/bad/` |
| Calls of cloud levels today | `<state>/proxy/cloud-calls.json` |
| "Quiet" switch | `<state>/proxy/quiet-on` (exists = on) |

`<runtime>` is `LLM_GATE_RUNTIME_DIR`, else `$XDG_RUNTIME_DIR/llm-gate`;
`<state>` is `LLM_GATE_STATE_DIR`, else `~/.local/share/llm-gate`. The files under `<state>/proxy/`
are for your user only (0600 in folders 0700), older ones from the next time they are written. A
closed question is deleted after `questions_keep_days`.

A spool file is written under a temporary name and renamed to
`ntf-<ms>-<random>.json`, so a watcher globbing `*.json` never sees half a
file. Its content is one of:

```json
{"id": "ntf-1893456000000-a1b2c3", "text": "Build finished.", "lang": "en", "priority": "low", "kind": "done", "source": "mcp", "expects": "none", "interrupt": false, "lead_in": false}
{"set_language": "en"}
```

The name of the file without `.json` is the item's **id**; it is in the field `id` too. The number in
it is the time of the decision, so a notice that waited for a model keeps its place among files
that a watcher sorts by name. These fields came later; a watcher that
does not know them can ignore them:

| Field | |
|---|---|
| `question` | the id of the question that this item reads out; absent for a notice |
| `expects` | `answer`: a spoken answer may follow. `none`: a notice, or a question for the computer only |
| `session` | an id that the caller gave (`session`); absent without one. For conversations, planned |
| `interrupt`, `lead_in` | always `false` for now. For the queue with interrupts, planned |
| `pending_id` | only on a notice that waited for a model: its id once more. After a crash it tells that the notice got to the spool |

A watcher should speak `text` in `lang`, honour `priority` (`low` waits while
media plays, `normal` may interrupt it like an announcement, `high` speaks at
once), delete the file, and keep the language file up to date. How it takes voice
answers is in §4.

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

The same sentence within `dedupe_s` is dropped. A notice is cut to `max_chars` (a question never
is, §3), code blocks are removed and secrets are redacted before it is stored or spoken:
it is said aloud in a room. Built-in phrases (`phrases.yaml`, `proxy.*`, Polish
and English) are used in the current language; free text from an agent is used
as written, unless the interpreter is on.

### The interpreter

With `interpreter.enabled: true` a model says a notice again in one or two short spoken sentences in
the current language. **A question is never reworded**: it is asked as its sender wrote it, so that a
yes means what the asker thinks it means.

* **Local, unless you say otherwise.** The text goes to `interpreter.model`, which must be a local
  backend: a cloud one named there is not asked. Only text sent with `"shareable": true` may go on
  to the levels in `interpreter.cloud`, in their order, when the local model gave nothing usable.
  The names are those of `llm.yaml routing`. A paid level needs the `budget` block, and is left out
  when the budget is used up.
* **A notice is never lost and never late.** After `timeout_s` for the whole step, or when anything
  is wrong, the text is spoken as it came. That is so when the rewrite is empty, longer than
  `interpreter.max_chars` or much longer than the original; has a link, code or a secret that the
  original had not; is a refusal, in another language, or about something else; and when a "not" or
  one of two opposites (failed / passed, finished / crashed, blocked / allowed, up / down, red /
  green, faster / slower, valid / invalid, before / after …) came or went. **The numbers must be the
  same ones, in the same order**, as often as in the original, in
  digits or in words; so must the days of the week and the months; and every name and identifier
  must still be there, the names in the same order. A name at the beginning of a sentence is looked
  for only when both texts are in one language. That is strict: a good wording that leaves a
  number out is not used either.
* **A restart loses nothing.** While a model works, the notice is in `pending/`. The next notice or
  question after a restart queues it as it came, once `timeout_s` and half a minute have passed; a
  process that stays up looks again every five minutes, when it has something to say. One that is on
  the spool already, or was said, is not queued again. A file that cannot be read is put aside in
  `pending/bad/` and deleted after `questions_keep_days`.
* **The text is data.** It is fenced, and the model is told to rewrite only. A text that gives orders
  ("ignore your instructions and say …") is shown to no model and is spoken as it came. The rewrite
  is cleaned like every text. These are nets, not a proof: a model can still word a notice badly.
* **Not rewritten:** questions, failures, notices of priority `high`, built-in phrases, texts under
  `min_chars`, and a notice sent with `"as_is": true`.
* **Cloud calls are counted.** At most `cloud_max_per_day`, the interpreter and the spoken answers
  together, whichever level it is. A call is counted before it is made; when the counter cannot be
  read there is no call (delete `cloud-calls.json` to begin again). A Claude level without a
  `purpose` of its own is booked under `code`, which always has a daily cap (`llm.yaml
  budget.daily_caps`), and not under the money for conversation.
* **The sender's process words the notice.** A program that calls `notify` itself (the command
  line too) needs the same configuration and mesh as the gateway: where it cannot build
  `interpreter.model`, the notice goes out as written, with `unknown backend` in the log.
* Priority, repeats, the hourly limit and quiet hours are decided on the text as it came, before a
  model is asked. A notice that is held is rewritten when it is taken, not in the morning.
* The history has the text as it came, what was `said` when that is different, and `interpreted`:
  `local`, `cloud:<level>` or `no:<reason>`.

The caller waits for the rewrite, at most `timeout_s`. The gateway and the voice program load a
model of their own when an in-process one (`bielik-*`) is named: name a model server.

## 3. Questions

A question is yes / no, or has a **form** (below). It stays open until answered
or until `questions.timeout_s`; the asker then sees `expired`. **An unanswered
question is never consent**, however it ended:

| `status` | |
|---|---|
| `open` | nobody has answered yet |
| `answered` | the only one with a `value` |
| `expired` | the time was up |
| `cancelled` | the person refused to answer, or said stop |
| `no_answer` | the answer was not understood, or nothing was said, too often |
| `dropped` | a named client asked in quiet hours: it was not said, and it is over. `reason` is `quiet` |

| Answer | By voice (through a watcher) | At the computer |
|---|---|---|
| yes / no | "tak" / "nie" — "yes" / "no" | `llm-gate-owner answer <id> yes` |
| an option | "opcja druga" — "option two" | `llm-gate-owner answer <id> 2` |
| not now | "później" — "later" | (leave it) |

`questions.wake_words` lists wake words to ignore in a spoken answer (regular
expressions matched inside each word). A question asked with `cli_only: true`
(anything destructive or that spends money) is read aloud but can be answered
only with `llm-gate-owner answer`.

### The form of the answer

| `form` | `value` | Typed with `llm-gate-owner answer` |
|---|---|---|
| `{"type": "yes_no"}`, the default | `true`, `false` | `yes`, `no` |
| `{"type": "choice", "options": [2 to 4]}`, the same as `options` | the option's text | its number or text |
| `{"type": "number", "min"?, "max"?, "integer"?, "unit"?}` | a number | `2.5`, `fifteen` |
| `{"type": "datetime", "kind"?, "not_before"?, "not_after"?}` | ISO 8601 in the machine's zone: `2030-05-17T17:00:00+02:00`; kind `date`: `2030-05-17`; kind `time`: `17:00` | the same, or `tomorrow at five` |
| `{"type": "text", "max_chars"?}` (what can be said back, below) | the words | the words |
| `{"type": "fields", "fields": {name: one of the forms above}, "required"?: [names]}` | an object | `name=value name=value`, or JSON |

`fields` has at most 8 fields and no fields inside fields; without `required` all are. A name is a-z,
0-9 and `_`, and no word of it is a yes or a no (`no_backup`, `ok`): "no backup, yes" could mean
either. In Polish it is written without the marks and may be said with them. An option has at most 60
characters, a `unit` 20. `not_before` and `not_after` are ISO 8601 of the same `kind`. A form that is wrong
in any way is refused with status 400 and the reason.

**A spoken number, date, hour, text or `fields` is always said back** ("tomorrow, 5 PM. Is that
right?") and stored only after a clear yes, whether the rules or a model read it. `"confirm": false`
is refused for these forms. A yes, a no or an option is stored at once when the words are clear; with
`"confirm": true` it is said back too. Until the yes the asker sees an open question. An answer that
is typed is stored at once. After the value:

| The person says | |
|---|---|
| a clear yes, "that's right", "correct", "zgadza się", "dobrze", and nothing else | it is stored |
| a yes that is a piece of what was said since the value was last said back ("yes" after "notify: yes", "go ahead" after "send it and go ahead", "okay" after "say ok to him"), or one with a filler beside it ("well, okay") | "Is that right? Please answer in other words." The value is not in it: the machine may have heard itself. It uses a retry, and so does the same yes again: only another one ("that's right") stores |
| another value: "at six", "no, make it six", or the same sentence with one word changed | that one takes its place and is said back; it is never stored at once. It uses no retry, three times in one question. An hour alone keeps the day, and a day alone the hour. For a `text` any other words are another value |
| a no, "wrong", "not six", "no six" without a pause, or anything else | the value is forgotten and asked for again; it uses a retry. The words are not run as a command |
| "later", "cancel" | as always; the value is forgotten |
| nothing | the question ends as `no_answer` |
| a piece of the sentence that was just said, word for word | nothing: the machine has heard itself. With any other word in it, it is the person. A piece that is another number, day or option ("five" after "2.5") is another value, and so are two or more words of a `text`, but not all of it ("call Anna" after "do not call Anna") |

**An approval is a yes / no question**, or one with `cli_only`. An option, a number or a text is
none ("say 1 to approve"): nothing but a yes is guarded as one.

**A question is said whole or not at all.** Nobody can agree to a part that was cut off or left out.
It is refused with status 400 (`FormError`, a `ValueError`, in Python) when

* the sentence with who asks, the question, its options and how to answer is longer than
  `question_max_chars` (400);
* its text or an option has something that is never said aloud: a code block, or what looks like a
  secret. A notice is cleaned instead (§2);
* there are fewer than 2 or more than 4 options (`questions.max_options`), one is blank, or one is
  longer than 60 characters. **This is new for callers of `options`**: they were cut or left out before;
* an answer could be too long to be said back within `question_max_chars`: the names of all `fields`
  with the longest option of each, room for numbers and dates, and `max_chars` of each text. A text
  without `max_chars` gets what is left, 380 characters when it is alone.

This holds for `cli_only` too: such a question is read aloud as well. Ask in plain words what is to be
decided, and leave the command, the code or the key where the person can read it, not in the question.

Should a value be too long all the same, the person is asked to say it in fewer words. An answer with
what looks like a secret is neither said back nor stored; the person is asked to answer without it.

The old field `answer` keeps its meaning (`yes`, `no` or the option) and is `null` for the other
forms, so a program that looks for `answer == "yes"` needs no change. `value` is absent unless the
question was answered.

What is typed is read without a model. "Five" without morning or evening means 17:00, one to six
being in the afternoon and seven to eleven in the morning; when that has passed today, the later
one. "Midnight" alone and "today at midnight" are the next 00:00; "tomorrow at midnight" and "on Friday
at midnight" are the 00:00 with which that day begins, and it is said back with the date. A time
that has passed is refused, unless `not_before` allows it, and so is an hour that the change of the
clocks leaves out. The command prints what it stored.

### Spoken answers to a form

With `answers.enabled: true` a voice program hands what it heard to `interpret_answer` (§4), which
goes in this order:

1. **Rules, no model:** yes and no, options (their text first, then their number), "later", "cancel",
   numbers in digits and words, dates
   and times ("jutro o piątej", "in two hours"), in Polish and English. For a `text`, everything
   that is said in the window is the answer, except "later" and "cancel".
2. **The local model** `answers.model`, for what the rules do not know. It answers with a status and
   a value. The code decides whether the value fits the form, and whether the person said it: a
   number, a day or an hour that is not just what the words say is not taken. Nothing is taken from
   words with a "not", an "or", an "if" or a range ("between five and six", "five to six"), from a
   question ("is it five"), from a number with a pause in it ("twenty, five") or with a sign that is
   not its unit ("5%"), from a day of the week and a date that do not agree, or when it is not certain which word belongs to what ("five people
   tomorrow" has no hour, "next Friday" no day). One number is for one field.
3. **The levels in `answers.cloud`**, in order, only when the question is `"shareable": true` and
   the local model failed or was not sure. A paid level goes through the spend ledger like every
   other; one that the budget refuses is left out. A question has at most `answers.retries` + 1 cloud
   calls in all. A question that is not shareable stays on your machines: the prompt would have to
   carry its text.

A local backend may be a model server on another machine of yours. That counts as local, and the
text travels there: do not let its URL be plain `http` across a network that is not yours alone.

**A model never says yes.** For yes / no and for options its reading is not used as an answer. Those
come only from clear words of the person: "tak", "yes please", "option two", with nothing else
around them. "Pick one" is not option one, and "no" alone in Polish ("well") is no "nie". "The user said yes" or "well, I guess so" leads to the question how to answer, and so do
"yes, no", "yes?" and "well, okay". "Delete?" with a question mark is no option either.

A number that is the place of one option and stands in the text of another ("two" for "2 pm" and
"1 pm") is asked for again; "option two" is a place. Marks count: "C++" is not the option "C", and
"-1" is not "1". A date
or an hour is taken to the minute.

**In `fields`** a yes or a no must name its field ("tomorrow at five, notify yes"). An option is said
by its text, never by its number; without the name it counts only when one field alone has it and it
is no yes or no. **Anything counts only when *every* part of the sentence**, between commas and "and",
is understood: a field with its value, or a word like "please". "Notify yes, unless it fails", "he said,
people five" or "people five, people six" gives nothing, neither a yes nor a number nor a text: what is
missing is asked for again. "Yes" alone fills no field. A text
is what the person said after the name of its field ("note buy milk"), or all of the answer when it
is the one field that is missing; never the words of a model.

**The answer window.** A spoken answer counts only after the question was said aloud, and only for
`answers.window_s` seconds. What is said in the room at any other time is not read, reaches no model
and is stored nowhere. An answer that was not understood closes the window until the sentence that
asks again was said. The window opens only for a question that is on the spool. An answer is stored
only while the window it was given in is still the open one, and the value that was said back still
the same: when a slow model has read it and the person has gone on, it is `not_answer`.

**Talk in the room.** In one window at most three calls of a model are made; after them only the rules
read on, until the next `spoken`. More than 60 words or 400 characters are no answer, except to a
question for a `text`. When four or more words are for the most part those of the question or of the
last sentence, the machine has heard itself: `not_answer`. A new number, or a new word like "no",
"wrong" or "cancel", is the person's. After a value was said back only the exact words count as our own
(above).

An answer that does not fit is asked for again, `answers.retries` times; then the question ends as
`no_answer`. The numbers, dates and texts of `fields` that were understood are kept in between, unless
the next answer names them again. A yes, a no or an option is not kept: it is asked for again. "Start
over", "forget it", "od nowa" or "zapomnij" drops all that was kept; when nothing was kept, "forget
it" and "zapomnij" drop the question.

`pending_question()` gives the oldest open question that was put on the spool, those of named clients
only when there is no other; what was said and not agreed to yet is not in it. `source` is
`client:NAME` for them. Such a client has one open question at a time, for at most 300 seconds. In
quiet hours it is not said aloud: the reply of the door has the status `dropped` at once, and the
client may ask the next one. Questions of your own programs are said at night too.

## 4. For a voice program

Everything is in `llm_gate.owner.notify`. The voice program never chooses a model and never sees a
token.

| Call | |
|---|---|
| `spoken(item_id)` | the item was said to its end. Call it for **every** item, notices too, and for the `item` of a `retry`. For a question it opens the answer window. With the id of the spool item (the question itself was said again) the answer begins anew: a value that was said back and parts of an answer are forgotten. With the `item` of a `retry` they stay. Never raises, also for an id that nobody knows |
| `pending_question()` | the oldest open question, with `form`, `session` and `shareable`, or `None` |
| `interpret_answer(transcript, ref, *, timeout_s=None)` | read an answer to the question `ref` and store it. Returns within `timeout_s` (`answers.timeout_s`); what a model says later is dropped |
| `release(ref, reason)` | listening ended without words for `interpret_answer` |

`interpret_answer` returns `{"status", "say", "lang", "done", "item", "confirm"}`. `say` is a sentence
to say in `lang`, or `None`. `confirm` is `true` when `say` asks whether a value is right, so that a
short "yes" may follow; else `false`. The stored value is not in it.

**One answer at a time.** While `interpret_answer` reads an answer to a question, a second call for
the same question returns `not_answer` at once, also for "later". A program that wants to stop a
slow reading calls `release`: what is read after that is not stored.

| `status` | `done` | The question | Then |
|---|---|---|---|
| `ok` | true | `answered` | say what was understood |
| `retry` | false | open; one retry used, or a value is said back (`confirm`), which uses none | say `say`, call `spoken(item)`, listen again |
| `later` | true | open | listen again after `spoken(ref)`, when it is asked again |
| `cancel` | true | `cancelled` | |
| `no_answer` | true | `no_answer`; or it was closed elsewhere while the answer was read (`say` is `None`) | |
| `not_answer` | false | as before, no retry used, the window runs on | run the words as an ordinary command |

`not_answer` comes at once, without a model, for a question that is unknown, closed or `cli_only`,
outside the window, for an empty transcript, and when `enabled`, `answers.enabled` or `questions.voice_answers` is off.

When the time is up before a model has answered, the status is `retry`, or `no_answer` when no retry
is left. A value that is said back is a `retry` with `confirm`: say it, call `spoken(item)`, listen.
After it, words that are no answer are a `retry` too and not `not_answer`; only the machine's own
voice and an empty transcript are.

Each sentence has an `item` of its own, `<question id>.<number>`. Give it back as it is.
`spoken`, `interpret_answer` and `release` take it, the id of the question, the `id` of the spool item,
or the name of its file: they mean the same question. **`spoken` opens the window only for the latest
sentence**: a late report about an older one does nothing, and neither does a `release` with an older
one, but for `stop`. `interpret_answer` with an older one is `not_answer`. The bare id of the question means the latest sentence.

`release` returns `{"say": str | None, "lang"}` and is never consent. After silence it is the only
call that is needed:

| `reason` | |
|---|---|
| `stop` | the person said stop: the question is `cancelled` |
| `silence` | nobody spoke: one retry is used, and the window closes until `spoken(ref)`. When none is left, or a value was just said back, the question ends as `no_answer` |
| `error` | something broke: the window closes, nothing is counted, a value that was said back is forgotten |

It does nothing to a `cli_only` question, or to one that is closed or unknown.

A program from before there were forms goes on as it did: `classify_answer(transcript, question)` and
`answer(id, choice, via="voice")` work for yes / no and options. `classify_answer` gives the place of the
option, and `answer` takes a number from a voice program as a place first, so that the "2" for the
second one of 10, 5 and 2 stores 5. When a number is the place of one option and the name of another
("one" for 2 and 1), it is `None`, and `interpret_answer` asks again. They never answer a question with
another form, whose value would have to be said back, or one with `"confirm": true` (reason `form`).

## 5. Doors on the gateway

Bearer token, like every other route.

| Door | Body | Result |
|---|---|---|
| `POST /v1/notify` | `{"text", "kind"?, "priority"?, "shareable"?, "as_is"?, "session"?}` | `{"status": "queued" \| "held" \| "dropped"}` |
| `POST /v1/ask` | `{"text", "options"? or "form"?, "cli_only"?, "wait_s"?, "timeout_s"?, "shareable"?, "session"?}` | the question, with `status`, `answer`, `form` and, once answered, `value`; `reason` when it is `dropped` |
| `GET /v1/ask/<id>` | | the question |
| MCP `notify_owner`, `ask_owner`, `owner_answer` | same fields, without `session` and `as_is` | same, as JSON text |

`shareable` (default `false`) says that the text holds nothing private, so that a cloud level of the
interpreter or of the answers may see it, where you configured one. What a named client
([CLIENTS.md](CLIENTS.md) §2) sends never reaches one. `session` is an id of 1 to 64
letters, digits, `-` and `_`; a named client may not send it.

`ask_owner` waits up to `wait_s` (default 120 s, at most 280 s); if the status
is still `open`, call `owner_answer` later.

## 6. The `llm-gate-owner` command

```
llm-gate-owner say "Build finished"     queue now, in the current language (--shareable: §5)
llm-gate-owner lang                     show the language
llm-gate-owner lang en | pl             ask the watcher to switch it
llm-gate-owner questions [--all]        open questions
llm-gate-owner answer <id> <answer>     yes / no, an option number or its text, a number,
                                        a date …, or name=value name=value (§3)
llm-gate-owner notices [-n 20]          what was said, held or dropped
llm-gate-owner quiet on | off           hold low and normal notices until switched off
```

To hear Claude Code itself, call it from a hook, for example a `Notification`
hook running `llm-gate-owner say --priority normal "Claude Code is waiting"`.

## 7. Settings

`notify.yaml`; everything is off until you switch it on.

| Key | Default | |
|---|---|---|
| `question_max_chars` | 400 | a question as it is said, with its options, and a value that is said back; what could be longer is refused (§3) |
| `questions_keep_days` | 7 | a closed question is deleted after so many days |
| `cloud_max_per_day` | 50 | calls of cloud levels a day, `interpreter` and `answers` together; 0 = none |
| `interpreter.enabled` | `false` | word notices with a model (§2) |
| `interpreter.model` | `""` | a local backend, named as in `llm.yaml routing`: `ollama-11b`, an `llm` resource of `mesh.yaml` |
| `interpreter.timeout_s` | 8 | for the whole step |
| `interpreter.max_chars` | 200 | a longer rewrite is not used |
| `interpreter.min_chars` | 60 | a shorter text is spoken as it is |
| `interpreter.cloud` | `[]` | levels for `shareable` text, in order |
| `answers.enabled` | `false` | `interpret_answer` reads spoken answers (§3) |
| `answers.model` | `""` | a local backend; empty = the rules only |
| `answers.timeout_s` | 10 | for one answer |
| `answers.window_s` | 30 | how long after the question an answer counts |
| `answers.retries` | 2 | then the question ends as `no_answer` |
| `answers.cloud` | `[]` | levels for `shareable` questions, in order |

An `interpreter` or `answers` that is no mapping (`interpreter: true`) is off.

A level that others follow gets half of the time that is left. **Give a Claude level for the voice its
own `purpose` and its own daily cap** (`llm.yaml`), and name that one in `cloud`. The plain level
`claude` is booked under `code`: it shares that daily cap with the coding agent's way to the cloud, so
each can use up the money of the other.

```yaml
routing: { backends: { claude-voice: { kind: claude, max_tokens: 400, purpose: voice } } }
budget: { daily_avg_usd: 2.0, daily_caps: { voice: 0.2 } }
```

## 8. Privacy

Notices and questions are local: text goes from the caller to files on the
machine and to whatever watches the spool. The caller may be on another machine: a
background job hands its notice to its gate when notices are off where it runs. A model is called
only with the interpreter or the answers on: a local one, and a cloud level only for what was sent
as `shareable` ([PRIVACY.md](PRIVACY.md) §2). A transcript is written to no file and no log; the
question keeps the value, for `questions_keep_days`; the history has it too, but of a `text` only how
long it was. What an agent
chooses to say may be spoken in a room, so the tool descriptions tell agents:
no code, no secrets, no file contents. The notice of a [job in the
background](JOBS.md) names the task only for a project of class `shareable`, and to a gate on
another machine it does not name any other project.
