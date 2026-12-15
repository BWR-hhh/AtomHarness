"""A single-turn chat client over an OpenAI-compatible endpoint: a fixed system prefix (cacheable), the user text and
the images of the call, with one JSON retry and token accounting."""
from __future__ import annotations

import base64, json, os, re, time
from typing import Any


class LLM:
    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None, reasoning_effort: str = "low", log_path: str | None = None,
                 max_completion_tokens: int = 4000):
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url or os.environ.get("OPENAI_BASE_URL"), api_key=api_key or os.environ.get("OPENAI_API_KEY"), timeout=600, max_retries=2)
        self.model = model; self.effort = reasoning_effort; self.max_completion_tokens = max_completion_tokens   # reasoning tokens count against it
        self.calls = 0; self.in_tokens = 0; self.out_tokens = 0; self.cached_tokens = 0; self.secs = 0.0
        self.log_path = log_path

    @staticmethod
    def _img(b: bytes) -> dict:
        return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b).decode()}}

    def ask(self, prefix: str, user_text: str, images: list[bytes] = (), tag: str = "") -> dict[str, Any]:
        content: list[dict] = [{"type": "text", "text": user_text}] + [self._img(b) for b in images]
        messages = [{"role": "system", "content": prefix}, {"role": "user", "content": content}]
        t0 = time.time(); text = ""; err = None
        for attempt in range(2):
            kwargs = dict(model=self.model, messages=messages, max_completion_tokens=self.max_completion_tokens)
            try:
                try:
                    r = self.client.chat.completions.create(reasoning_effort=self.effort, **kwargs)
                except TypeError:
                    r = self.client.chat.completions.create(**kwargs)
                text = r.choices[0].message.content or ""
                u = getattr(r, "usage", None)
                if u:
                    self.in_tokens += int(getattr(u, "prompt_tokens", 0) or 0); self.out_tokens += int(getattr(u, "completion_tokens", 0) or 0)
                    det = getattr(u, "prompt_tokens_details", None); self.cached_tokens += int(getattr(det, "cached_tokens", 0) or 0) if det else 0
                parsed = self._parse(text)
                if parsed is not None:
                    break
                messages.append({"role": "assistant", "content": text}); messages.append({"role": "user", "content": "That was not valid JSON. Reply with the JSON object only."})
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {str(e)[:300]}"; parsed = None; time.sleep(5)
        self.calls += 1; self.secs += time.time() - t0
        rec = {"tag": tag, "secs": round(time.time() - t0, 1), "images": len(images), "text": text, "parsed": parsed, "error": err}
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps({"tag": tag, "prefix_chars": len(prefix), "user": user_text, "images": len(images), "reply": text, "error": err, "secs": rec["secs"]}) + "\n")
        return rec

    @staticmethod
    def _parse(text: str):
        t = text.strip()
        m = re.search(r"\{.*\}", t, re.S)
        if not m:
            return None
        for cand in (m.group(0), t):
            try:
                return json.loads(cand)
            except Exception:  # noqa: BLE001
                continue
        return None

    def stats(self) -> dict:
        return {"llm_calls": self.calls, "input_tokens": self.in_tokens, "cached_tokens": self.cached_tokens, "output_tokens": self.out_tokens, "llm_secs": round(self.secs, 1)}
