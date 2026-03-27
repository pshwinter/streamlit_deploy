"""
애니메이션 추천 — 홈 (멀티페이지 진입점)
"""

from __future__ import annotations

import sys
from pathlib import Path

# Streamlit Community Cloud 등에서 루트 모듈(openai_chat_helpers 등) import 보장
_ROOT = Path(__file__).resolve().parent
_rp = str(_ROOT)
if _rp not in sys.path:
    sys.path.insert(0, _rp)

import streamlit as st

st.set_page_config(
    page_title="애니메이션·영화·드라마 추천",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🎬 애니메이션·영화·드라마 추천")
st.markdown(
    "왼쪽 사이드바에서 **애니메이션·영화·드라마 추천** 페이지로 이동하면, 콘텐츠 유형·장르·연령·원작 유무 등을 기준으로 "
    "성인 콘텐츠를 제외한 작품을 추천하고, 스포일러 없는 간단 요약과 표지·플랫폼 정보를 함께 볼 수 있습니다."
)
st.markdown(
    "**로또 번호 추천** 페이지에서는 역대 당첨 데이터를 바탕으로 출현 빈도를 보고, "
    "자주 나온 번호에 가중을 둔 **과거에 당첨되지 않은 6개 조합**을 추천받을 수 있습니다."
)
