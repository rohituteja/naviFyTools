"""Small provider-only chat client for jobs that must not import naviDJ.

Only generation JSON configuration is used. No Subsonic, embedding, or naviDJ
global state is touched.
"""

import copy
import time

import requests

import llm_config
from ollama_utils import normalize_ollama_url


class ChatError(RuntimeError):
    """Safe-to-log provider chat failure."""


def _thinking_payload(api, thinking, model_metadata):
    thinking = thinking or {"mode": "boolean", "enabled": True}
    if not isinstance(thinking, dict):
        raise ValueError("thinking selection must be an object")
    enabled = thinking.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError("thinking enabled must be boolean")
    mode = thinking.get("mode", "boolean")
    if mode not in {"boolean", "level"}:
        raise ValueError(f"Unsupported thinking mode '{mode}'")
    level = thinking.get("level")
    params = model_metadata.get("params", {}) if isinstance(model_metadata, dict) else {}
    compat = model_metadata.get("compat", {}) if isinstance(model_metadata, dict) else {}
    if not isinstance(params, dict):
        params = {}
    if not isinstance(compat, dict):
        compat = {}

    if api == "ollama":
        if mode == "boolean":
            return {"think": enabled}
        if isinstance(level, bool):
            return {"think": level}
        normalized = str(level).lower() if level is not None else ""
        if normalized in {"true", "false"}:
            return {"think": normalized == "true"}
        if normalized in {"off", "none"}:
            return {"think": False}
        raise ValueError("Native Ollama transport does not support this reasoning level")

    extra_body = copy.deepcopy(params.get("extra_body", {}))
    if not isinstance(extra_body, dict):
        extra_body = {}
    template_kwargs = copy.deepcopy(params.get("chat_template_kwargs", {}))
    if not isinstance(template_kwargs, dict):
        template_kwargs = {}
    existing_extra_kwargs = extra_body.get("chat_template_kwargs", {})
    if isinstance(existing_extra_kwargs, dict):
        template_kwargs = {**existing_extra_kwargs, **template_kwargs}
    uses_chat_template = (
        compat.get("thinkingFormat") == "qwen-chat-template"
        or bool(template_kwargs)
        or "chat_template_kwargs" in extra_body
    )
    normalized_level = str(level).lower() if level is not None else ""

    if mode == "level":
        if level is None:
            raise ValueError("Reasoning level mapping produced no wire value")
        if uses_chat_template:
            template_kwargs["enable_thinking"] = enabled and normalized_level not in {"off", "none"}
            if enabled and normalized_level not in {"off", "none", "true", "false"}:
                template_kwargs["reasoning_effort"] = level
            elif normalized_level in {"true", "false"}:
                template_kwargs["enable_thinking"] = normalized_level == "true"
            extra_body["chat_template_kwargs"] = template_kwargs
            return {"extra_body": extra_body}
        result = {"reasoning_effort": level}
        if extra_body:
            result["extra_body"] = extra_body
        return result

    template_kwargs["enable_thinking"] = enabled
    extra_body["chat_template_kwargs"] = template_kwargs
    return {"extra_body": extra_body}


def _content(response, api):
    try:
        payload = response.json()
    except Exception as exc:
        raise ChatError("LLM returned invalid JSON") from exc
    if api == "ollama":
        content = (payload.get("message") or {}).get("content") if isinstance(payload, dict) else None
    else:
        choices = payload.get("choices") if isinstance(payload, dict) else None
        content = choices[0].get("message", {}).get("content") if choices else None
    if not isinstance(content, str) or not content.strip():
        raise ChatError("LLM returned empty content")
    return content


def chat(provider, model_id, messages, max_tokens=1200, thinking=None, model_metadata=None):
    """Call one configured provider without naviDJ globals or side effects."""
    api = llm_config.normalize_api(provider.get("api", "openai-completions"))
    base = str(provider.get("baseUrl", provider.get("base_url", provider.get("base", "")))).rstrip("/")
    if not base:
        raise ValueError("Generation provider baseUrl is required")
    key = llm_config.api_key(provider)
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    model_metadata = model_metadata or {}
    payload = {
        "model": model_id,
        "messages": messages,
        "stream": False,
    }
    if api == "ollama":
        payload.update(_thinking_payload(api, thinking, model_metadata))
        payload["options"] = {"num_predict": max_tokens}
        url = normalize_ollama_url(base) + "/chat"
    else:
        payload.update(_thinking_payload(api, thinking, model_metadata))
        payload["response_format"] = {"type": "json_object"}
        payload["max_tokens"] = max_tokens
        url = base + "/chat/completions"

    last_error = None
    for attempt in range(3):
        current = copy.deepcopy(payload)
        try:
            response = requests.post(url, json=current, headers=headers, timeout=600)
        except requests.RequestException as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(1 + attempt)
                continue
            raise ChatError(f"LLM request failed for model {model_id}") from exc

        status = response.status_code
        if status == 400 and "response_format" in current and attempt == 0:
            current.pop("response_format", None)
            try:
                response = requests.post(url, json=current, headers=headers, timeout=600)
                status = response.status_code
            except requests.RequestException as exc:
                raise ChatError(f"LLM request failed for model {model_id}") from exc
        if status == 400 and "startswith" in response.text.lower():
            extra = current.setdefault("extra_body", {})
            if isinstance(extra, dict) and "chat_id" not in extra:
                extra["chat_id"] = "navidj-self-improve"
                try:
                    response = requests.post(url, json=current, headers=headers, timeout=600)
                    status = response.status_code
                except requests.RequestException as exc:
                    raise ChatError(f"LLM request failed for model {model_id}") from exc
        if status == 429 or status >= 500:
            last_error = ChatError(f"LLM HTTP {status} for model {model_id}")
            if attempt < 2:
                time.sleep(1 + attempt)
                continue
            raise last_error
        if status >= 400:
            raise ChatError(f"LLM HTTP {status} for model {model_id}")
        return _content(response, api)
    raise ChatError(f"LLM request failed for model {model_id}") from last_error
