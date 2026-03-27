"""
OpenAI API 기반 일반 챗봇 (스트리밍).
Streamlit Community Cloud: Settings → Secrets 에 OPENAI_API_KEY 설정.
"""

from __future__ import annotations

import sys
from pathlib import Path

# app.py보다 이 페이지만 단독 실행될 때를 대비해 루트를 path에 추가
_root = Path(__file__).resolve().parents[1]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

import streamlit as st

from openai_chat_helpers import (
    build_messages,
    create_client,
    resolve_openai_api_key,
    stream_chat_completion,
)

try:
    st.set_page_config(
        page_title="OpenAI 챗봇",
        page_icon="💬",
        layout="wide",
        initial_sidebar_state="expanded",
    )
except Exception:
    pass

_DEFAULT_SYSTEM = (
    "당신은 친절하고 간결한 한국어로 답하는 도우미입니다. "
    "모르는 내용은 추측하지 말고 그렇게 말해 주세요."
)


def _sidebar_api_key() -> str:
    """Secrets/환경 변수 우선, 없으면 사이드바 비밀 입력."""
    k = resolve_openai_api_key()
    if k:
        return k
    return (st.session_state.get("openai_chat_api_key_input") or "").strip()


with st.sidebar:
    st.markdown("### OpenAI")
    st.caption(
        "배포(Streamlit Cloud)에서는 **Secrets**에 `OPENAI_API_KEY`를 넣으세요. "
        "로컬은 환경 변수 또는 아래 입력."
    )
    if not resolve_openai_api_key():
        st.text_input(
            "API 키 (세션 한정)",
            type="password",
            key="openai_chat_api_key_input",
            placeholder="sk-...",
            help="공용 PC에서는 사용 후 지우거나 브라우저를 닫으세요.",
        )
    st.divider()
    model = st.selectbox(
        "모델",
        options=["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1"],
        index=0,
    )
    temperature = st.slider("temperature", 0.0, 2.0, 0.7, 0.1)
    with st.expander("시스템 프롬프트"):
        system_prompt = st.text_area(
            "역할·톤",
            value=_DEFAULT_SYSTEM,
            height=160,
            key="openai_chat_system_prompt",
        )
    if st.button("대화 초기화", use_container_width=True):
        st.session_state.pop("openai_chat_messages", None)
        st.rerun()

api_key = _sidebar_api_key()

st.title("💬 OpenAI 챗봇")
st.caption("OpenAI Chat Completions API · 응답은 스트리밍으로 표시됩니다.")

if not api_key:
    st.warning(
        "API 키가 없습니다. "
        "**Streamlit Cloud** → 앱 → **Settings → Secrets**에 다음을 추가하세요:\n\n"
        "```\nOPENAI_API_KEY = \"sk-...\"\n```\n\n"
        "로컬에서는 환경 변수 `OPENAI_API_KEY` 또는 왼쪽 사이드바 입력을 사용하세요."
    )
    st.stop()

if "openai_chat_messages" not in st.session_state:
    st.session_state.openai_chat_messages = []

messages = st.session_state.openai_chat_messages
sp = (
    st.session_state.get("openai_chat_system_prompt") or _DEFAULT_SYSTEM
).strip() or _DEFAULT_SYSTEM

for m in messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if prompt := st.chat_input("메시지를 입력하세요"):
    messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    try:
        client = create_client(api_key)
        api_messages = build_messages(messages, system_prompt=sp)
        with st.chat_message("assistant"):
            full = st.write_stream(
                stream_chat_completion(
                    client,
                    api_messages,
                    model=model,
                    temperature=float(temperature),
                )
            )
        if full:
            messages.append({"role": "assistant", "content": full})
    except Exception as e:
        st.error(f"OpenAI 호출 오류: `{e}`")
        messages.append(
            {
                "role": "assistant",
                "content": f"(오류로 답변을 생성하지 못했습니다: {e})",
            }
        )
