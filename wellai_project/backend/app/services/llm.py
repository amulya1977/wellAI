from __future__ import annotations

import json
import os
from typing import Any, Dict

from dotenv import load_dotenv

load_dotenv()


class LLMService:
    def __init__(self) -> None:
        self.demo_mode = os.getenv("DEMO_MODE", "true").lower() == "true"
        self.api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.model = os.getenv("OPENAI_MODEL", "gpt-5-mini")
        if not self.api_key:
            self.demo_mode = True
        self._client = None

    @property
    def mode(self) -> str:
        return "demo" if self.demo_mode else f"openai:{self.model}"

    def _client_instance(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=self.api_key)
        return self._client

    def json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        if self.demo_mode:
            raise RuntimeError("LLM json() called in demo mode")

        client = self._client_instance()
        response = client.responses.create(
            model=self.model,
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            text={"format": {"type": "json_object"}},
        )
        raw = response.output_text
        return json.loads(raw)
