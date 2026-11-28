import asyncio
from collections import defaultdict
from typing import Any

import requests

from rlm.clients.base_lm import BaseLM
from rlm.core.types import ModelUsageSummary, UsageSummary


class LocalVLLMClient(BaseLM):
    """
    Pure-local Applied AI Lab client for vLLM's OpenAI-compatible chat endpoint.

    This avoids the OpenAI Python SDK entirely and talks to the local server via requests.
    It is intentionally kept outside the upstream `rlm` package tree so the local overlay
    is easier to distinguish from the authors' original codebase.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        base_url: str | None = None,
        **kwargs: Any,
    ):
        if not model_name:
            raise ValueError("model_name is required for LocalVLLMClient.")
        if not base_url:
            raise ValueError("base_url is required for LocalVLLMClient.")

        super().__init__(model_name=model_name, **kwargs)
        self.api_key = api_key or "EMPTY"
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()

        self.model_call_counts: dict[str, int] = defaultdict(int)
        self.model_input_tokens: dict[str, int] = defaultdict(int)
        self.model_output_tokens: dict[str, int] = defaultdict(int)
        self.model_total_tokens: dict[str, int] = defaultdict(int)

        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _build_payload(
        self,
        prompt: str | list[dict[str, Any]],
        model: str | None = None,
    ) -> dict[str, Any]:
        model_name = model or self.model_name
        payload = {"model": model_name}
        for key, value in self.kwargs.items():
            if key != "model_name":
                payload[key] = value
        return payload

    def _looks_like_serialized_chat_prompt(self, prompt: str) -> bool:
        return "<|start_header_id|>" in prompt and "<|eot_id|>" in prompt

    def _completion_payload(
        self,
        prompt: str,
        model: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        payload = self._build_payload(prompt, model)
        payload["prompt"] = prompt
        if self._looks_like_serialized_chat_prompt(prompt) and "stop" not in payload:
            payload["stop"] = ["<|eot_id|>", "\n\n"]
        return "text", payload

    def _chat_payload(
        self,
        prompt: str | list[dict[str, Any]],
        model: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        if isinstance(prompt, str):
            messages = [{"role": "user", "content": prompt}]
        elif isinstance(prompt, list) and all(isinstance(item, dict) for item in prompt):
            messages = prompt
        else:
            raise ValueError(f"Invalid prompt type: {type(prompt)}")

        payload = self._build_payload(prompt, model)
        payload["messages"] = messages
        return "chat", payload

    def _request(
        self,
        mode: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        endpoint = "/completions" if mode == "text" else "/chat/completions"
        response = self.session.post(
            f"{self.base_url}{endpoint}",
            headers=self._headers(),
            json=payload,
            timeout=self.timeout,
        )
        if not response.ok:
            raise requests.HTTPError(
                f"{response.status_code} error from local vLLM {endpoint}: {response.text}",
                response=response,
            )
        return response.json()

    def _track_usage(self, model: str, usage: dict[str, Any] | None) -> None:
        if usage is None:
            raise ValueError("No usage data received from local vLLM server.")

        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens))

        self.model_call_counts[model] += 1
        self.model_input_tokens[model] += prompt_tokens
        self.model_output_tokens[model] += completion_tokens
        self.model_total_tokens[model] += total_tokens

        self.last_prompt_tokens = prompt_tokens
        self.last_completion_tokens = completion_tokens

    def completion(self, prompt: str | list[dict[str, Any]], model: str | None = None) -> str:
        if isinstance(prompt, str) and self._looks_like_serialized_chat_prompt(prompt):
            mode, payload = self._completion_payload(prompt, model)
        else:
            mode, payload = self._chat_payload(prompt, model)

        data = self._request(mode, payload)
        self._track_usage(payload["model"], data.get("usage"))

        choices = data.get("choices")
        if not choices:
            raise ValueError("No choices returned from local vLLM server.")

        if mode == "text":
            content = choices[0].get("text")
            if content is None:
                raise ValueError("No text returned from local vLLM server.")
            return str(content)

        message = choices[0].get("message", {})
        content = message.get("content")
        if content is None:
            raise ValueError("No message content returned from local vLLM server.")
        return str(content)

    async def acompletion(
        self,
        prompt: str | list[dict[str, Any]],
        model: str | None = None,
    ) -> str:
        return await asyncio.to_thread(self.completion, prompt, model)

    def get_usage_summary(self) -> UsageSummary:
        return UsageSummary(
            model_usage_summaries={
                model: ModelUsageSummary(
                    total_calls=self.model_call_counts[model],
                    total_input_tokens=self.model_input_tokens[model],
                    total_output_tokens=self.model_output_tokens[model],
                )
                for model in self.model_call_counts
            }
        )

    def get_last_usage(self) -> ModelUsageSummary:
        return ModelUsageSummary(
            total_calls=1,
            total_input_tokens=self.last_prompt_tokens,
            total_output_tokens=self.last_completion_tokens,
        )
