"""
OpenAI Chat Completions 스트리밍 — Streamlit 챗봇용.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

from openai import OpenAI


def resolve_openai_api_key() -> str:
    """환경 변수 OPENAI_API_KEY 또는 Streamlit secrets (평면·중첩 키 모두)."""
    k = os.environ.get("OPENAI_API_KEY", "").strip()
    if k:
        return k
    try:
        import streamlit as st

        if not hasattr(st, "secrets"):
            return ""
        sec = st.secrets
        # 평면: OPENAI_API_KEY = "sk-..."
        v = sec.get("OPENAI_API_KEY", "") if hasattr(sec, "get") else ""
        if isinstance(v, str) and v.strip():
            return v.strip()
        # 중첩: [openai] api_key = "sk-..."
        try:
            nested = sec.get("openai", {}) if hasattr(sec, "get") else {}
            if isinstance(nested, dict):
                v2 = nested.get("api_key", "")
                if isinstance(v2, str) and v2.strip():
                    return v2.strip()
        except Exception:
            pass
    except Exception:
        pass
    return ""


def create_client(api_key: str) -> OpenAI:
    return OpenAI(api_key=api_key)


def stream_chat_completion(
    client: OpenAI,
    messages: list[dict[str, str]],
    *,
    model: str = "gpt-4o-mini",
    temperature: float = 0.7,
) -> Iterator[str]:
    """assistant 토큰을 순서대로 yield (스트리밍)."""
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        stream=True,
    )
    for chunk in stream:
        ch = chunk.choices[0]
        if ch.delta and ch.delta.content:
            yield ch.delta.content


def build_messages(
    history: list[dict[str, Any]],
    *,
    system_prompt: str,
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = [{"role": "system", "content": system_prompt.strip()}]
    for m in history:
        role = m.get("role")
        content = m.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str):
            continue
        c = content.strip()
        if not c:
            continue
        out.append({"role": role, "content": c})
    return out
