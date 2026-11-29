"""LLM clients. All return LLMResult with token counts so each lifecycle step can be costed.

* HFLocalLLM       - Hugging Face transformers, runs locally (CPU or GPU). Token counts come from the tokenizer.
* OpenAICompatLLM  - any OpenAI-compatible /chat/completions endpoint. Token counts come from the API "usage".
* ScriptedLLM      - replays fixed outputs; only for unit tests, never for reported numbers.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Protocol


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    model: str
    finish_reason: str = "stop"


class LLMClient(Protocol):
    model_id: str

    def chat(self, messages: list[dict], *, temperature: float = 0.0, max_tokens: int = 256,
             json_only: bool = False) -> LLMResult: ...

    def count_tokens(self, text: str) -> int: ...

    def describe(self) -> dict: ...


def json_complete(text: str) -> bool:
    """True once the text contains one complete top-level JSON object."""
    depth, in_str, esc, started = 0, False, False, False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
            started = True
        elif ch == "}" and started:
            depth -= 1
            if depth == 0:
                return True
    return False


class HFLocalLLM:
    def __init__(self, model_id: str, revision: str | None = None, dtype: str = "bfloat16", threads: int = 0,
                 seed: int = 121):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

        if threads:
            torch.set_num_threads(threads)
        set_seed(seed)
        self.torch = torch
        self.model_id = model_id
        self.revision = revision
        self.dtype = dtype
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=getattr(torch, dtype))
        self.model.eval()

    def count_tokens(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False))

    def _stopper(self, prompt_len: int):
        from transformers import StoppingCriteria, StoppingCriteriaList

        tok, torch = self.tok, self.torch

        class JsonStop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                done = json_complete(tok.decode(input_ids[0, prompt_len:], skip_special_tokens=True))
                return torch.full((input_ids.shape[0],), done, dtype=torch.bool, device=input_ids.device)

        return StoppingCriteriaList([JsonStop()])

    def chat(self, messages: list[dict], *, temperature: float = 0.0, max_tokens: int = 256,
             json_only: bool = False) -> LLMResult:
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tok(prompt, return_tensors="pt", add_special_tokens=False)
        prompt_len = enc["input_ids"].shape[1]
        kwargs = {"max_new_tokens": max_tokens, "pad_token_id": self.tok.eos_token_id}
        if temperature > 0:
            kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
        else:
            kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        if json_only:
            kwargs["stopping_criteria"] = self._stopper(prompt_len)
        started = time.perf_counter()
        with self.torch.inference_mode():
            out = self.model.generate(**enc, **kwargs)
        new = out[0, prompt_len:]
        text = self.tok.decode(new, skip_special_tokens=True).strip()
        finish = "length" if len(new) >= max_tokens and not (json_only and json_complete(text)) else "stop"
        return LLMResult(text, prompt_len, int(len(new)), round((time.perf_counter() - started) * 1000, 1),
                         self.model_id, finish)

    def describe(self) -> dict:
        import platform

        import transformers

        return {"backend": "hf-transformers", "model": self.model_id, "revision": self.revision,
                "dtype": self.dtype, "quantization": "none", "device": "cpu" if not self.torch.cuda.is_available()
                else self.torch.cuda.get_device_name(0), "torch": self.torch.__version__,
                "transformers": transformers.__version__, "threads": self.torch.get_num_threads(),
                "decoding": "greedy when temperature is 0", "batch_size": 1, "machine": platform.platform()}


class OpenAICompatLLM:
    def __init__(self, model_id: str, base_url: str, api_key: str = "", timeout: float = 120.0):
        import requests

        self.requests = requests
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def count_tokens(self, text: str) -> int:
        # Approximation used only for prompt-part shares; billed counts come from the API's "usage" field.
        return max(1, round(len(text) / 4))

    def chat(self, messages: list[dict], *, temperature: float = 0.0, max_tokens: int = 256,
             json_only: bool = False) -> LLMResult:
        body = {"model": self.model_id, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        if json_only:
            body["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        started = time.perf_counter()
        resp = self.requests.post(f"{self.base_url}/chat/completions", json=body, headers=headers,
                                  timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        usage = data.get("usage") or {}
        choice = data["choices"][0]
        return LLMResult(choice["message"]["content"].strip(), usage.get("prompt_tokens", 0),
                         usage.get("completion_tokens", 0), round((time.perf_counter() - started) * 1000, 1),
                         data.get("model", self.model_id), choice.get("finish_reason", "stop"))

    def describe(self) -> dict:
        return {"backend": "openai-compatible", "model": self.model_id, "base_url": self.base_url}


class ScriptedLLM:
    """Test double: returns queued outputs in order and counts tokens by whitespace."""

    def __init__(self, outputs: list[str | dict], model_id: str = "scripted"):
        self.outputs = [o if isinstance(o, str) else json.dumps(o) for o in outputs]
        self.model_id = model_id
        self.calls: list[list[dict]] = []

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def chat(self, messages: list[dict], *, temperature: float = 0.0, max_tokens: int = 256,
             json_only: bool = False) -> LLMResult:
        self.calls.append(messages)
        if not self.outputs:
            raise AssertionError("ScriptedLLM ran out of outputs")
        text = self.outputs.pop(0)
        prompt = sum(self.count_tokens(m["content"]) for m in messages)
        return LLMResult(text, prompt, self.count_tokens(text), 0.0, self.model_id)

    def describe(self) -> dict:
        return {"backend": "scripted", "model": self.model_id}


def make_llm(settings) -> LLMClient:
    if settings.llm_backend == "hf":
        return HFLocalLLM(settings.llm_model, settings.llm_revision or None, settings.llm_dtype,
                          settings.llm_threads, settings.llm_seed)
    if settings.llm_backend == "openai":
        return OpenAICompatLLM(settings.llm_model, settings.llm_base_url, settings.llm_api_key)
    raise ValueError(f"unknown SM_LLM_BACKEND '{settings.llm_backend}' (use 'hf' or 'openai')")
