<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
---
name: library-cli
kind: library
applies_when:
  stack: [cli, command-line, "command line", argparse, click, typer, "python package", "npm package", sdk]
topics:
  - "Which versions of the language must it support?"
traps:
  - "A program that prints a traceback for a wrong argument is not finished: one line on standard error and exit code 2."
  - "What a script reads goes to standard output, everything else to standard error."
---
A library: a small public interface that is written down, no output and no global state on import,
errors as types of its own. A command-line tool: `--help` and `--version`, exit code 0 only when it
did what was asked, input from a file or from standard input, no colour when the output is no
terminal. Test the tool as a user does, by starting it.
