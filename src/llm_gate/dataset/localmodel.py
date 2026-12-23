# SPDX-License-Identifier: AGPL-3.0-or-later
"""Answers of a local model, cached by content.

The cache makes a rebuild repeatable: the same prompt to the same model name
gives the stored answer, not a new one. Only names in ``agent.yaml eval.models``
may be asked. The gate can let Claude answer for a coding model when its local
servers are down (``cloud_fallback``), so every request says
``X-LLM-Gate-Cloud: never``: prompts hold private code and must stay local.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from llm_gate.eval.agent import Gateway, ModelError

_REFUSED = re.compile(r"HTTP 4(?:00|13|22)\b")  # about this prompt; the rest is about the gate


class NotNow(RuntimeError):
    """The model may not be used at the moment (a shared GPU is busy)."""


class LocalGateway(Gateway):
    """The harness's gate client, pinned to local servers whatever its default."""

    cloud_header = "never"


class LocalModel:
    def __init__(
        self,
        gateway: Gateway | None,
        model: str,
        cache: Path,
        *,
        allowed: frozenset[str],
        max_tokens: int = 900,
        busy: Callable[[], str] = lambda: "",
        retry_s: tuple[float, ...] = (5, 15, 30, 60),
    ) -> None:
        if model not in allowed:
            raise ValueError(f"{model!r} is not one of the local models {sorted(allowed)}")
        self.gateway = gateway
        self.model = model
        self.cache = cache
        self.max_tokens = max_tokens
        self.busy = busy
        self.retry_s = retry_s
        self.asked = 0
        self.cached = 0

    def _chat(self, body: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
        """One request; a gate that is down (a restart) is waited for."""
        assert self.gateway is not None
        if getattr(self.gateway, "cloud_header", "never") != "never":
            raise ValueError("the dataset's gate client must not allow a cloud model")
        for pause in self.retry_s:
            try:
                return self.gateway.chat(body)
            except ModelError as e:
                if _REFUSED.match(str(e)):
                    raise
                time.sleep(pause)
        return self.gateway.chat(body)

    def ask(self, prompt: str) -> str:
        """The model's answer (temperature 0, no thinking); ``""`` when it has
        none for this prompt. Raises :class:`NotNow` when it cannot be reached:
        an outage must not pass for a thousand unanswered questions."""
        key = hashlib.sha256(f"{self.model}\0{self.max_tokens}\0{prompt}".encode()).hexdigest()
        path = self.cache / key[:2] / f"{key}.json"
        if path.exists():
            self.cached += 1
            return str(json.loads(path.read_text("utf-8"))["answer"])
        if self.gateway is None:
            return ""
        if why := self.busy():
            raise NotNow(why)
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.max_tokens,
            "temperature": 0,
            "seed": 1,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            resp, headers = self._chat(body)
        except ModelError as e:
            if _REFUSED.match(str(e)):
                return ""  # this prompt, not the gate
            raise NotNow(f"{self.model}: {e}") from e
        self.asked += 1
        choice = (resp.get("choices") or [{}])[0]
        answer = str((choice.get("message") or {}).get("content") or "")
        if not answer or choice.get("finish_reason") == "length":
            return ""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "model": self.model,
                    "upstream": headers.get("x-llm-gate-upstream", ""),
                    "answer": answer,
                },
                ensure_ascii=False,
            ),
            "utf-8",
        )
        return answer


def json_object(text: str) -> dict[str, Any]:
    """The first JSON object in a reply (``{}`` when there is none)."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return {}
    try:
        d = json.loads(m.group(0))
    except ValueError:
        return {}
    return d if isinstance(d, dict) else {}


__all__ = ["LocalGateway", "LocalModel", "NotNow", "json_object"]
