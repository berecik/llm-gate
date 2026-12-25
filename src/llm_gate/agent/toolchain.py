# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which programs a stack needs, and what to install when they are not there. Looked
at while the person still talks, so that nobody confirms a plan that cannot be built."""

from __future__ import annotations

import os
import re
import shutil

from llm_gate.agent.setup_run import SetupConfig

#: (words of a stack, programs: one of each group is enough, how to get them)
_NEEDS: tuple[tuple[str, tuple[tuple[str, ...], ...], str], ...] = (
    (
        r"flutter|\bdart\b",
        (("flutter",),),
        "the Flutter SDK (https://docs.flutter.dev/get-started/install)",
    ),
    (
        r"react|vue|svelte|angular|vite|next\.?js|nuxt|typescript|javascript|node|expo|astro",
        (("node",), ("npm", "pnpm", "yarn", "bun")),
        "Node.js with npm (https://nodejs.org, or your system's package)",
    ),
    (r"\bgo(lang)?\b", (("go",),), "Go (https://go.dev/dl, or your system's package)"),
    (r"\brust\b|\bcargo\b", (("cargo",),), "Rust (https://rustup.rs)"),
    (
        r"python|django|fastapi|flask",
        (("python3",), ("uv", "pip", "pip3", "poetry")),
        "Python 3 and uv (https://docs.astral.sh/uv)",
    ),
    (r"\bkotlin\b|\bjava\b|spring", (("java",),), "a JDK (https://adoptium.net)"),
    (r"\bphp\b|laravel", (("php",), ("composer",)), "PHP and Composer"),
    (r"\bruby\b|rails", (("ruby",), ("bundle",)), "Ruby and Bundler"),
    (r"\.net|c#", (("dotnet",),), "the .NET SDK"),
)


def missing_toolchain(stack: str, cfg: SetupConfig) -> list[str]:
    """One line for each toolchain that ``stack`` needs and that is not found where the
    setup commands run."""
    out = []
    for words, groups, how in _NEEDS:
        if not re.search(words, stack.lower()):
            continue
        for group in groups:
            if any(shutil.which(p, path=cfg.path()) for p in group):
                continue
            here = next((w for p in group if (w := shutil.which(p))), "")
            if here:
                folder = os.path.dirname(os.path.dirname(os.path.realpath(here)))
                out.append(
                    f"{group[0]} is installed, but setup commands do not see it there: add its "
                    f"folder ({folder}) to new.setup.tool_dirs in agent.yaml"
                )
            else:
                out.append(f"{group[0]} is not installed. Install {how}")
    return out


__all__ = ["missing_toolchain"]
