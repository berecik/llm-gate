# SPDX-License-Identifier: AGPL-3.0-or-later
"""Answers of a local model, cached by content.

The cache makes a rebuild repeatable: the same prompt to the same model name
gives the stored answer, not a new one. Only names in ``agent.yaml eval.models``
may be asked. The gate can let Claude answer for a coding model when its local
servers are down (``cloud_fallback``), so every request says
``X-LLM-Gate-Cloud: never``: prompts hold private code and must stay local.

Every request also says ``x_rag: false``. A ``+rag`` name or ``rag: first`` in the
gate's configuration would otherwise add passages of other projects to the
prompt. Conversation models (``gate-rag`` …) know neither switch and are refused.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from llm_gate.dataset import private
from llm_gate.eval.agent import GateGone, Gateway, ModelError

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
        from llm_gate.gateway.server import MODELS

        if model.removesuffix(":latest") in MODELS:
            raise ValueError(f"{model!r} is a conversation model; the dataset needs a coding model")
        self.gateway = gateway
        self.model = model
        self.cache = cache
        self.max_tokens = max_tokens
        self.busy = busy
        self.retry_s = retry_s
        self.asked = 0
        self.cached = 0

    def _chat(self, body: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
        """One request, asked again after a failure that is not about the prompt.
        A gate that was away for ``gate_wait_s`` has been waited for already."""
        assert self.gateway is not None
        if getattr(self.gateway, "cloud_header", "never") != "never":
            raise ValueError("the dataset's gate client must not allow a cloud model")
        body = {**body, "x_rag": False}
        for pause in self.retry_s:
            try:
                return self.gateway.chat(body)
            except GateGone:
                raise
            except ModelError as e:
                if _REFUSED.match(str(e)):
                    raise
                time.sleep(pause)
        return self.gateway.chat(body)

    def ask(self, prompt: str) -> str:
        """The model's answer (temperature 0, no thinking); ``""`` when it has
        none for this prompt. Raises :class:`NotNow` when it cannot be reached:
        an outage must not pass for a thousand unanswered questions."""
        # "x_rag" is in the key: an answer from before it was sent may rest on
        # passages of another project and is not used again.
        key = hashlib.sha256(
            f"x_rag=false\0{self.model}\0{self.max_tokens}\0{prompt}".encode()
        ).hexdigest()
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
        if "x_engine" in resp or headers.get("x-llm-gate-passages", "0") != "0":
            raise ValueError(f"the gate added, or may have added, passages for {self.model!r}")
        self.asked += 1
        choice = (resp.get("choices") or [{}])[0]
        answer = str((choice.get("message") or {}).get("content") or "")
        if not answer or choice.get("finish_reason") == "length":
            return ""
        private.make_dir(self.cache)
        private.make_dir(path.parent)
        private.write_text(
            path,
            json.dumps(
                {
                    "model": self.model,
                    "upstream": headers.get("x-llm-gate-upstream", ""),
                    "answer": answer,
                },
                ensure_ascii=False,
            ),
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
