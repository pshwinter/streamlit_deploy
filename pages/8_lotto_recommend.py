"""
로또 6/45 — 역대 당첨 분석 및 빈도 기반 추천(미등장 조합).
"""

import base64
import html
import os
import random
import json
import hashlib
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from lotto_chatgpt import gpt_recommend_lotto_numbers
from lotto_realestate import get_apt_trade_ref_key, resolve_apt_price_32pye_for_label

from lotto_engine import (
    after_tax_lotto_prize_krw,
    best_never_drawn_combo,
    build_frequency,
    extract_combo_from_birthdate,
    draw_sequence_has_gaps,
    fetch_draws,
    combo_drawing_matches,
    freq_top_percent,
    recommend_never_drawn,
)

try:
    st.set_page_config(page_title="로또 번호 추천", page_icon="🎱", layout="wide")
except Exception:
    # 멀티페이지에서 이미 app.py 등이 설정한 경우 중복 호출 예외 방지
    pass


@st.cache_data(ttl=7200, show_spinner=False)
def load_draws_cached():
    return fetch_draws()


try:
    with st.spinner("역대 당첨 데이터를 불러오는 중입니다… (처음 한 번은 GitHub·동행복권 연동으로 시간이 걸릴 수 있습니다)"):
        draws = load_draws_cached()
except Exception as e:
    st.error(f"당첨 데이터를 불러오지 못했습니다. 네트워크를 확인한 뒤 다시 시도해 주세요.\n\n`{e}`")
    st.stop()

latest = draws[-1]
pre_tax = latest.get("first_prize_pre_tax_krw")
winners = latest.get("first_prize_winners")
post_tax = after_tax_lotto_prize_krw(pre_tax) if pre_tax is not None else None

_LUCK_ICONS_BG = (
    "🍀✨🌟⭐💫🎰🎲🎯🎊🎉🔮💎🌈🎁🏆🪙🧧🎀🎪🎠🍀✨🌟⭐💫🎰🎯🎊🎉🔮💎🌈🎁🏆"
)
_LUCK_ICONS_ROW = "🍀 ✨ 🌟 ⭐ 💫 🎰 🎲 🎯 🎊 🎉 🔮 💎 🌈 🎁 🏆 🪙"


def _praying_cat_svg_html(w: int = 48, *, flip: bool = False, opacity: float = 0.92) -> str:
    """기도하는 듯한 자세(앞발 모음)의 고양이 일러스트(SVG)."""
    tf = "scaleX(-1)" if flip else "none"
    return (
        f'<span style="display:inline-block;vertical-align:middle;opacity:{opacity};transform:{tf};'
        f'transform-origin:center;" aria-hidden="true">'
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="{w}" height="{w}">'
        '<ellipse cx="32" cy="50" rx="14" ry="9" fill="#f59e0b"/>'
        '<circle cx="32" cy="28" r="15" fill="#fbbf24"/>'
        '<path d="M17 18L19 7L28 14Z" fill="#ea580c"/>'
        '<path d="M47 18L45 7L36 14Z" fill="#ea580c"/>'
        '<path d="M23 27Q26 22 29 27" stroke="#78350f" stroke-width="1.2" fill="none" stroke-linecap="round"/>'
        '<path d="M35 27Q38 22 41 27" stroke="#78350f" stroke-width="1.2" fill="none" stroke-linecap="round"/>'
        '<ellipse cx="32" cy="34" rx="2" ry="1.5" fill="#f87171"/>'
        '<ellipse cx="32" cy="46" rx="9" ry="5" fill="#fff7ed" stroke="#d97706" stroke-width="1"/>'
        '<path d="M26 45L32 40L38 45" fill="none" stroke="#d97706" stroke-width="1"/>'
        '<path d="M48 48Q54 38 52 24" stroke="#d97706" stroke-width="2.5" fill="none" stroke-linecap="round"/>'
        "</svg></span>"
    )


_PRAYING_CAT_ASSET = "cat_praying_user.png"


def _key_near_white_background_rgba(im):
    """알파가 없거나 사진 주변이 밝은 벽·바닥일 때 배경을 투명에 가깝게."""
    px = im.load()
    w, h = im.size
    for y in range(h):
        for x in range(w):
            r, g, b, a = px[x, y]
            if a < 8:
                continue
            mx, mn = max(r, g, b), min(r, g, b)
            avg = (r + g + b) / 3.0
            # 고양이 털·그림자는 채도·대비가 있으므로, 거의 흰 벽·바닥만 제거
            if mx - mn < 32 and avg > 228:
                px[x, y] = (r, g, b, 0)
    return im


def _edge_flood_background_rgba(im):
    """가장자리와 색이 비슷한 영역을 배경으로 보고 투명 처리(rembg 없을 때 보조)."""
    import numpy as np
    from collections import deque

    arr = np.array(im.convert("RGBA"))
    h, w, _ = arr.shape
    rgb = arr[:, :, :3].astype(np.float32)
    visited = np.zeros((h, w), dtype=bool)
    bg = np.zeros((h, w), dtype=bool)
    ep = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]], axis=0)
    ref = np.median(ep, axis=0)
    tol = 40.0

    q = deque()
    for x in range(w):
        q.append((x, 0))
        q.append((x, h - 1))
    for y in range(h):
        q.append((0, y))
        q.append((w - 1, y))

    while q:
        x, y = q.popleft()
        if x < 0 or x >= w or y < 0 or y >= h or visited[y, x]:
            continue
        visited[y, x] = True
        if float(np.linalg.norm(rgb[y, x] - ref)) <= tol:
            bg[y, x] = True
            for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                q.append((x + dx, y + dy))

    out = arr.copy()
    out[bg, 3] = 0
    return Image.fromarray(out, "RGBA")


def _remove_bg_rembg(im):
    """rembg로 전경만 남김. 실패 시 None."""
    try:
        from rembg import remove
    except ImportError:
        return None
    from io import BytesIO

    try:
        buf = BytesIO()
        im.save(buf, format="PNG")
        raw = remove(buf.getvalue())
        from PIL import Image

        return Image.open(BytesIO(raw)).convert("RGBA")
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def _asset_praying_cat_cutout_data_uri(filename: str, mtime_ns: int, *, max_dim: int = 1600) -> str:
    """고양이 실사만: 투명 PNG data URI. rembg로 배경 제거, 없으면 가장자리 flood + 밝은색 키."""
    _ = mtime_ns
    from io import BytesIO

    from PIL import Image

    p = Path(__file__).resolve().parent.parent / "assets" / filename
    if not p.is_file():
        return ""
    try:
        im = Image.open(p)
        if im.mode == "P":
            im = im.convert("RGBA")
        elif im.mode in ("RGB", "L"):
            im = im.convert("RGBA")
        elif im.mode != "RGBA":
            im = im.convert("RGBA")

        # rembg는 큰 이미지에서 느리므로 처리용으로 한 변 최대 1100px
        ow, oh = im.size
        proc_max = 1100
        if max(ow, oh) > proc_max:
            im_proc = im.copy()
            im_proc.thumbnail((proc_max, proc_max), Image.Resampling.LANCZOS)
        else:
            im_proc = im

        cut = _remove_bg_rembg(im_proc)
        if cut is not None:
            im = cut
        else:
            im = im_proc
            im = _edge_flood_background_rgba(im)
            a_ch = im.split()[3]
            if a_ch.getextrema() == (255, 255):
                im = _key_near_white_background_rgba(im)

        im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        buf = BytesIO()
        im.save(buf, format="PNG", optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    except Exception:
        return ""


def _cat_cutout_large_html(src: str) -> str:
    """배경 없는(투명 PNG) 고양이 실사를 왼쪽 열 너비·뷰포트 높이에 맞춰 크게 표시."""
    if not src:
        return ""
    src_esc = src.replace("&", "&amp;")
    return (
        f'<div style="width:100%;min-height:min(62vh,900px);margin-top:0.65rem;margin-bottom:0.25rem;'
        f'display:flex;align-items:center;justify-content:center;padding:0.15rem 0 0.35rem;'
        f'pointer-events:none;line-height:0;background:transparent;box-sizing:border-box;">'
        f'<img src="{src_esc}" alt="" loading="lazy" decoding="async" '
        f'style="width:100%;max-width:100%;height:auto;max-height:min(78vh,940px);object-fit:contain;'
        f'object-position:center bottom;display:block;filter:drop-shadow(0 3px 12px rgba(0,0,0,0.1));"/></div>'
    )


def _get_cat_cutout_data_uri_if_available() -> str:
    """고양이 실사 PNG data URI — rembg 등 무거운 처리는 여기서만(미등장 조합 블록 직전). 모듈 로드 시 실행하지 않음."""
    if os.environ.get("LOTTO_SKIP_CAT", "").strip() in ("1", "true", "yes"):
        return ""
    p = Path(__file__).resolve().parent.parent / "assets" / _PRAYING_CAT_ASSET
    if not p.is_file():
        return ""
    return _asset_praying_cat_cutout_data_uri(
        _PRAYING_CAT_ASSET, int(p.stat().st_mtime_ns), max_dim=1600
    )


_CAT_TL = f'<div style="position:absolute;left:4px;top:2px;z-index:4;pointer-events:none;">{_praying_cat_svg_html(44)}</div>'
_CAT_TR = f'<div style="position:absolute;right:4px;top:2px;z-index:4;pointer-events:none;">{_praying_cat_svg_html(44, flip=True)}</div>'
_CAT_BL = f'<div style="position:absolute;left:6px;bottom:2px;z-index:4;pointer-events:none;">{_praying_cat_svg_html(40, opacity=0.88)}</div>'
_CAT_BR = f'<div style="position:absolute;right:6px;bottom:2px;z-index:4;pointer-events:none;">{_praying_cat_svg_html(40, flip=True, opacity=0.88)}</div>'


# 빨·주·노·초·파·보 — 1~6번째 공마다 다른 색 (그라데이션, 번호 가독성용 글자색)
_LOTTO_RAINBOW: list[tuple[str, str]] = [
    (
        "radial-gradient(circle at 30% 28%, #fecaca 0%, #ef4444 40%, #991b1b 100%)",
        "#fff",
    ),
    (
        "radial-gradient(circle at 30% 28%, #fed7aa 0%, #f97316 40%, #9a3412 100%)",
        "#fff",
    ),
    (
        "radial-gradient(circle at 30% 28%, #fef9c3 0%, #facc15 45%, #a16207 100%)",
        "#422006",
    ),
    (
        "radial-gradient(circle at 30% 28%, #bbf7d0 0%, #22c55e 40%, #14532d 100%)",
        "#fff",
    ),
    (
        "radial-gradient(circle at 30% 28%, #bfdbfe 0%, #3b82f6 40%, #1e3a8a 100%)",
        "#fff",
    ),
    (
        "radial-gradient(circle at 30% 28%, #e9d5ff 0%, #a855f7 40%, #581c87 100%)",
        "#fff",
    ),
]


def _lotto_ball_html(
    value: int,
    *,
    size: str = "lg",
    slot_index: int | None = None,
    is_bonus: bool = False,
) -> str:
    """정원형 공. slot_index 0~5면 무지개 순, is_bonus면 회색."""
    px = 52 if size == "lg" else 40
    fz = 1.05 if size == "lg" else 0.88
    if is_bonus:
        bg = (
            "radial-gradient(circle at 30% 28%, #cbd5e1 0%, #94a3b8 45%, "
            "#64748b 78%, #334155 100%)"
        )
        fg = "#fff"
        ts = "0 1px 2px rgba(0,0,0,0.35)"
    elif slot_index is not None:
        bg, fg = _LOTTO_RAINBOW[slot_index % 6]
        ts = "0 1px 2px rgba(0,0,0,0.35)" if fg == "#fff" else "0 1px 0 rgba(255,255,255,0.35)"
    else:
        bg = (
            "radial-gradient(circle at 30% 28%, #fde68a 0%, #fbbf24 38%, "
            "#f59e0b 72%, #b45309 100%)"
        )
        fg = "#fff"
        ts = "0 1px 2px rgba(0,0,0,0.35)"
    return (
        f"<div style='box-sizing:border-box;width:{px}px;height:{px}px;min-width:{px}px;min-height:{px}px;"
        f"border-radius:50%;background:{bg};"
        f"box-shadow:inset 2px 2px 5px rgba(255,255,255,0.45),"
        f"inset -3px -5px 8px rgba(0,0,0,0.28),0 2px 6px rgba(0,0,0,0.18);"
        f"display:flex;align-items:center;justify-content:center;"
        f"color:{fg};font-weight:800;font-size:{fz}rem;"
        f"text-shadow:{ts};'>{value}</div>"
    )


def _lotto_balls_row_html(nums: list[int], *, size: str = "lg") -> str:
    return "".join(_lotto_ball_html(n, size=size, slot_index=i) for i, n in enumerate(nums))


def _fmt_eok_shortfall(amount_won: int) -> str:
    """부족액 등을 '약 N억원' / '약 N만원' 형식으로."""
    if amount_won <= 0:
        return "0원"
    if amount_won >= 100_000_000:
        e = amount_won / 100_000_000
        s = f"{e:.2f}".rstrip("0").rstrip(".")
        return f"약 {s}억원"
    if amount_won >= 10_000:
        return f"약 {amount_won // 10_000}만원"
    return f"{amount_won:,}원"


# 서울·세대 수 공개 자료 등으로 2천 세대 이상 대단지로 알려진 단지 예시(참고용)
_SEOUL_MEGA_APTS_2000: list[tuple[str, str]] = [
    ("송파구", "헬리오시티"),
    ("강동구", "고덕 아이파크"),
    ("강동구", "고덕 그라시움"),
    ("송파구", "잠실 롯데캐슬 골드"),
    ("송파구", "잠실 리센츠"),
    ("송파구", "문정 래미안"),
    ("송파구", "잠실 트리지움"),
    ("송파구", "잠실 엘스"),
    ("강남구", "디에이치 퍼스티어"),
    ("강남구", "래미안 강남"),
    ("서초구", "반포 래미안"),
    ("마포구", "마포 래미안 힐스테이트"),
    ("강서구", "마곡 힐스테이트"),
    ("양천구", "목동 신시가지 아이파크"),
    ("영등포구", "여의도 자이"),
    ("구로구", "신도림 디큐브시티"),
    ("노원구", "상계 주공"),
    ("성동구", "서울숲 더샵"),
    ("은평구", "불광 롯데캐슬"),
    ("강동구", "고덕 롯데캐슬"),
]


def _seoul_open_api_key() -> str:
    """서울 열린데이터광장 Open API 인증키 — [서울시 부동산 실거래가](https://data.seoul.go.kr/dataList/OA-21275/S/1/datasetView.do)."""
    try:
        return str(st.secrets.get("SEOUL_OPEN_API_KEY") or "").strip()
    except Exception:
        return os.environ.get("SEOUL_OPEN_API_KEY", "").strip()


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _cached_apt_price_32pye(
    apt_label: str,
    ref_key: tuple[int, int, int, int],
) -> tuple[int, str]:
    """ref_key: lotto_realestate 실거래 집계 창(시작·끝 연·월) — 창이 바뀌면 캐시 키가 달라지도록만 사용."""
    _ = ref_key
    return resolve_apt_price_32pye_for_label(
        apt_label,
        service_key=_seoul_open_api_key(),
        known_pairs=_SEOUL_MEGA_APTS_2000,
    )


def _pick_random_seoul_mega_apt_label() -> str:
    gu, name = random.choice(_SEOUL_MEGA_APTS_2000)
    return f"서울 {gu} {name}"


# 실수령 그리드 — 아파트 외(차·가방·치킨)는 후보 풀에서 무작위(새로고침 시 재추첨)
# 튜플: (표시명, 참고가격 원, 이미지 URL, img alt, 짧은 각주)

# 기존 썸네일 72px 대비 약 6배
_SPENDING_IMG_MAX_PX = 72 * 6

# 서울 고층 아파트 단지 실사. 새로고침 시 무작위 교체
_SPENDING_APT_PHOTOS: list[tuple[str, str]] = [
    (
        "https://upload.wikimedia.org/wikipedia/commons/d/d3/Seoul_Apartment_Buildings_%281509272335%29.jpg",
        "서울 아파트 단지",
    ),
    (
        "https://upload.wikimedia.org/wikipedia/commons/a/a6/Nowon-gu_Apartment_buildings_with_Lotte_World_Tower.jpg",
        "노원구 아파트·롯데월드타워",
    ),
    (
        "https://upload.wikimedia.org/wikipedia/commons/2/2e/Apartment_Daechi-dong_Seoul_Korea_001.jpg",
        "대치동 아파트 단지",
    ),
    (
        "https://upload.wikimedia.org/wikipedia/commons/e/ec/Seoul_garak_APT.jpg",
        "서울 가락 아파트",
    ),
    (
        "https://upload.wikimedia.org/wikipedia/commons/b/b4/Daechi_Dongbo_Centreville_Apartment_Complex_2.jpg",
        "대치동 동보센트레빌",
    ),
    (
        "https://upload.wikimedia.org/wikipedia/commons/0/02/Ttukseom_apartment_buildings_seoul.jpg",
        "뚝섬 인근 아파트 단지",
    ),
    (
        "https://upload.wikimedia.org/wikipedia/commons/a/a4/Wide_view_of_Nowon-gu_Apartment_buildings.jpg",
        "노원구 아파트 단지 전경",
    ),
    (
        "https://upload.wikimedia.org/wikipedia/commons/a/ab/Jamsil_Apartment_Complex_Phase_5_%286196571900%29.jpg",
        "잠실 아파트 단지",
    ),
]
# 무작위 노출 차량은 아래 브랜드만: 벤츠·BMW·아우디·맥라렌·람보르기니·포르쉐·페라리·현대·테슬라·기아·애스턴마틴·롤스로이스·마이바흐
_SPENDING_CARS: list[tuple[str, int, str, str, str]] = [
    (
        "메르세데스-벤츠 E-Class",
        88_000_000,
        "https://upload.wikimedia.org/wikipedia/commons/0/06/MERCEDES-BENZ_E-CLASS_%28W213%29_China.jpg",
        "메르세데스-벤츠 E-Class W213",
        "트림별 상이",
    ),
    (
        "BMW M4 쿠페",
        125_000_000,
        "https://www.bmwusa.com/content/dam/bmw/marketUS/bmwusa_com/vehicles/m-models/m4-coupe/overview/2024/BMW-M4-Coupe-Overview-Desktop.jpg",
        "BMW M4 쿠페",
        "신차가·옵션 참고",
    ),
    (
        "아우디 R8 V10 쿠페",
        280_000_000,
        "https://upload.wikimedia.org/wikipedia/commons/d/d2/2018_Audi_R8_Coupe_V10_plus_Front.jpg",
        "아우디 R8 V10 plus",
        "신차가·옵션 참고",
    ),
    (
        "맥라렌 720S",
        320_000_000,
        "https://upload.wikimedia.org/wikipedia/commons/0/0b/Mc_Laren_720_s_2017-av.jpg",
        "맥라렌 720S",
        "트림·환율 참고",
    ),
    (
        "람보르기니 우라칸 테크니카",
        350_000_000,
        "https://upload.wikimedia.org/wikipedia/commons/6/61/Lamborghini_Hurac%C3%A1n_Tecnica_1X7A7430.jpg",
        "람보르기니 우라칸 테크니카",
        "신차가·옵션 참고",
    ),
    (
        "포르쉐 911 카레라 S 쿠페",
        168_000_000,
        "https://upload.wikimedia.org/wikipedia/commons/b/b8/Porsche_992_Carrera_S_coupe_IMG_5838.jpg",
        "포르쉐 992 카레라 S 쿠페",
        "신차가·옵션 참고",
    ),
    (
        "페라리 F8 트리뷰토",
        400_000_000,
        "https://upload.wikimedia.org/wikipedia/commons/d/d6/Ferrari_F8_Tributo_DSC_7013.jpg",
        "페라리 F8 트리뷰토",
        "신차가·옵션·세금 참고",
    ),
    (
        "현대 아이오닉 5",
        52_000_000,
        "https://upload.wikimedia.org/wikipedia/commons/c/c1/Hyundai_Ioniq_5_IAA_2021_1X7A0189.jpg",
        "현대 아이오닉 5",
        "트림별 상이",
    ),
    (
        "테슬라 모델 Y",
        62_000_000,
        "https://upload.wikimedia.org/wikipedia/commons/5/5c/Tesla_Model_Y_1X7A6211.jpg",
        "테슬라 모델 Y",
        "보조금·트림 참고",
    ),
    (
        "기아 EV6 GT",
        72_000_000,
        "https://upload.wikimedia.org/wikipedia/commons/d/dc/Kia_EV6_GT_IMG_8171.jpg",
        "기아 EV6 GT",
        "트림별 상이",
    ),
    (
        "애스턴마틴 DB11 AMR",
        280_000_000,
        "https://upload.wikimedia.org/wikipedia/commons/5/58/Aston_Martin_DB11_AMR_1X7A0202.jpg",
        "애스턴마틴 DB11 AMR",
        "신차가·옵션 참고",
    ),
    (
        "롤스로이스 팬텀 VIII",
        550_000_000,
        "https://upload.wikimedia.org/wikipedia/commons/b/b8/Rolls-Royce_Phantom_VIII_Series_I_IMG_9101.jpg",
        "롤스로이스 팬텀 VIII",
        "커스텀·세금 참고",
    ),
    (
        "마이바흐 S 680 (Z223)",
        220_000_000,
        "https://upload.wikimedia.org/wikipedia/commons/8/86/Mercedes-Maybach_Z223_680_IAA_2021_1X7A0287.jpg",
        "메르세데스-마이바흐 S 680",
        "등급·옵션 참고",
    ),
]
_SPENDING_BAGS: list[tuple[str, int, str, str, str]] = [
    (
        "디올 레이디 디올 스트랩 백 스몰",
        8_700_000,
        "https://upload.wikimedia.org/wikipedia/commons/b/bd/Dior_silver_Boston_bag_Polochon.jpg",
        "디올 백",
        "디올 코리아 공홈·시즌·재질에 따라 변동",
    ),
    (
        "샤넬 클래식 핸드백(미디엄)",
        15_000_000,
        "https://upload.wikimedia.org/wikipedia/commons/9/9d/Chanel_2.55.jpg",
        "샤넬 2.55",
        "백화점·시즌별 상이",
    ),
    (
        "루이비통 네버풀 MM",
        2_600_000,
        "https://upload.wikimedia.org/wikipedia/commons/a/a5/Hacking_bandouliere_sac_Louis_Vuitton_noe_Toile_monogram_avant_apres.jpg",
        "루이비통 모노그램 백",
        "소재·시즌별 상이",
    ),
    (
        "에르메스 피코탄 PM",
        4_800_000,
        "https://upload.wikimedia.org/wikipedia/commons/d/db/Pink_Birkin_bag.jpg",
        "에르메스 백",
        "입고·재질에 따라 크게 변동",
    ),
    (
        "구찌 마몬트 스몰",
        3_300_000,
        "https://upload.wikimedia.org/wikipedia/commons/b/b7/Camp_-_Notes_on_Fashion_at_the_Met_-_Gucci_and_Louis_Vuitton_%2873828%29.jpg",
        "구찌·루이비통 전시",
        "공식몰·할인가 참고",
    ),
    (
        "프라다 나일론 토트",
        2_900_000,
        "https://upload.wikimedia.org/wikipedia/commons/d/d8/Prada_bag_and_jevellery.jpeg",
        "프라다 백",
        "사이즈·시즌별 상이",
    ),
]
_SPENDING_CHICKENS: list[tuple[str, int, str, str, str]] = [
    (
        "BBQ 황금올리브",
        22_000,
        "https://upload.wikimedia.org/wikipedia/commons/9/90/Korean_fried_chicken_bbq.jpg",
        "한식 프라이드 치킨",
        "매장·배달가 참고",
    ),
    (
        "교촌 허니 순살",
        25_000,
        "https://upload.wikimedia.org/wikipedia/commons/b/b3/Kyochon_fried_chicken_seoul.jpg",
        "교촌치킨 서울",
        "메뉴·사이즈별 상이",
    ),
    (
        "BHC 뿌링클",
        21_000,
        "https://upload.wikimedia.org/wikipedia/commons/6/6a/Yangnyeom_Chicken_Korean_fried_chicken.jpg",
        "양념치킨",
        "지점별 상이",
    ),
    (
        "굽네 고추바사삭",
        20_000,
        "https://upload.wikimedia.org/wikipedia/commons/a/aa/Korean_fried_chicken_240206.jpg",
        "한식 치킨",
        "세트가 참고",
    ),
    (
        "페리카나 양념치킨",
        19_000,
        "https://upload.wikimedia.org/wikipedia/commons/b/b5/Korean_fried_chicken_3.jpg",
        "한식 치킨",
        "1마리 기준 참고",
    ),
    (
        "치킨매니아 후라이드",
        18_000,
        "https://upload.wikimedia.org/wikipedia/commons/c/ca/Korean_fried_chicken_juicy.jpg",
        "한식 치킨",
        "지역·프로모션 참고",
    ),
]


def _pick_random_spending_bundle() -> dict[str, tuple]:
    return {
        "apt": random.choice(_SPENDING_APT_PHOTOS),
        "car": random.choice(_SPENDING_CARS),
        "bag": random.choice(_SPENDING_BAGS),
        "chicken": random.choice(_SPENDING_CHICKENS),
    }


def _spending_power_cell_html(photo_url: str, alt: str, inner_html: str) -> str:
    """실수령 구매력 한 칸: 위 실사, 아래 설명(1×4 행 배치용)."""
    src_esc = photo_url.replace("&", "&amp;")
    alt_esc = html.escape(alt)
    px = _SPENDING_IMG_MAX_PX
    img = (
        f'<img src="{src_esc}" alt="{alt_esc}" loading="lazy" decoding="async" '
        f'style="width:100%;max-width:{px}px;height:auto;aspect-ratio:1;object-fit:cover;'
        f'border-radius:14px;border:1px solid rgba(217,119,6,0.15);display:block;'
        f'margin:0 auto;background:#f8fafc;box-sizing:border-box;"/>'
    )
    return (
        '<div style="display:flex;flex-direction:column;align-items:stretch;gap:0.55rem;'
        'border:1px solid rgba(217,119,6,0.22);border-radius:14px;padding:0.65rem 0.7rem;'
        "background:rgba(255,251,235,0.45);box-sizing:border-box;min-width:0;width:100%;"
        'min-height:100%;">'
        f"{img}"
        f'<div style="font-size:0.82rem;line-height:1.45;color:#444;min-width:0;text-align:left;">'
        f"{inner_html}</div></div>"
    )


def spending_power_after_tax_html(
    post_tax: int,
    *,
    apt_label: str,
    apt_price_krw: int,
    apt_price_note: str = "",
    apt_photo: tuple[str, str],
    car: tuple[str, int, str, str, str],
    bag: tuple[str, int, str, str, str],
    chicken: tuple[str, int, str, str, str],
) -> str:
    """세후 1인 실수령 기준 구매력 — 1×4(한 줄 네 칸) 그리드 HTML."""
    e = html.escape
    apt_32pye = apt_price_krw
    apt_img_url, apt_img_alt = apt_photo
    c_name, c_price, c_photo, c_alt, c_foot = car
    b_name, b_price, b_photo, b_alt, b_foot = bag
    ch_name, ch_price, ch_photo, ch_alt, ch_foot = chicken

    apt_eok = apt_32pye / 100_000_000
    apt_eok_s = f"{apt_eok:.2f}".rstrip("0").rstrip(".")
    pc_eok = c_price / 100_000_000
    pc_eok_s = f"{pc_eok:.2f}".rstrip("0").rstrip(".")
    note_html = ""
    if apt_price_note:
        note_html = (
            f"<br/><span style='font-size:0.82rem;color:#64748b;line-height:1.35;'>"
            f"{e(apt_price_note)}</span>"
        )

    if post_tax >= apt_32pye:
        apt_inner = (
            f"<strong>{e(apt_label)}</strong> 32평 <strong>약 {apt_eok_s}억원</strong> 수준<br/>"
            f"세후 금액으로 <strong>구매 가능</strong>(추정){note_html}"
        )
    else:
        short = apt_32pye - post_tax
        apt_inner = (
            f"<strong>{e(apt_label)}</strong> 32평 <strong>약 {apt_eok_s}억원</strong><br/>"
            f"<strong>{e(_fmt_eok_shortfall(short))} 부족</strong>(추정){note_html}"
        )

    n_car = post_tax // c_price if c_price > 0 else 0
    if n_car >= 1:
        car_inner = (
            f"<strong>{e(c_name)}</strong><br/>"
            f"<span style='font-size:0.85rem;color:#57534e;'>{e(c_foot)}</span><br/>"
            f"1대 <strong>약 {pc_eok_s}억원</strong> 기준 → <strong>{n_car:,}대</strong> 구매 가능"
        )
    else:
        need = c_price - post_tax
        car_inner = (
            f"<strong>{e(c_name)}</strong><br/>"
            f"<span style='font-size:0.85rem;color:#57534e;'>{e(c_foot)}</span><br/>"
            f"1대 <strong>약 {pc_eok_s}억원</strong> 기준 → <strong>0대</strong><br/>"
            f"1대당 <strong>{e(_fmt_eok_shortfall(need))}</strong> 부족"
        )

    n_bag = post_tax // b_price if b_price > 0 else 0
    bag_inner = (
        f"<strong>{e(b_name)}</strong> 1개 <strong>{b_price:,}원</strong><br/>"
        f"<span style='font-size:0.85rem;color:#57534e;'>{e(b_foot)}</span><br/>"
        f"→ <strong>{n_bag:,}개</strong> 구매 가능"
    )

    n_ch = post_tax // ch_price if ch_price > 0 else 0
    chicken_inner = (
        f"<strong>{e(ch_name)}</strong> <strong>약 {ch_price:,}원</strong> 기준(1회·1마리 등 메뉴 참고)<br/>"
        f"<span style='font-size:0.85rem;color:#57534e;'>{e(ch_foot)}</span><br/>"
        f"→ <strong>{n_ch:,}마리</strong> 분량(동일 단가 가정)"
    )

    grid = (
        '<div style="width:100%;overflow-x:auto;-webkit-overflow-scrolling:touch;padding-bottom:0.25rem;">'
        '<div style="display:grid;grid-template-columns:repeat(4,minmax(0,1fr));'
        'gap:0.65rem 0.75rem;width:100%;min-width:920px;align-items:stretch;box-sizing:border-box;">'
        f'{_spending_power_cell_html(apt_img_url, apt_img_alt, apt_inner)}'
        f'{_spending_power_cell_html(c_photo, c_alt, car_inner)}'
        f'{_spending_power_cell_html(b_photo, b_alt, bag_inner)}'
        f'{_spending_power_cell_html(ch_photo, ch_alt, chicken_inner)}'
        "</div></div>"
    )
    return grid


def _week_id(d: date) -> str:
    iso = d.isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def _weekly_pick_path() -> Path:
    # pages/.. => project root
    return Path(__file__).resolve().parent.parent / "data" / "lotto_weekly_pick.json"


def _valid_six_combo(c) -> bool:
    if not isinstance(c, list) or len(c) != 6:
        return False
    if len(set(c)) != 6:
        return False
    return all(isinstance(x, int) and 1 <= x <= 45 for x in c)


def _load_weekly_pick(week_id_value: str) -> tuple[list[int] | None, list[list[int]]]:
    p = _weekly_pick_path()
    if not p.is_file():
        return None, []
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None, []
    if raw.get("week_id") != week_id_value:
        return None, []
    combo = raw.get("combo")
    if not _valid_six_combo(combo):
        return None, []
    combo = sorted(int(x) for x in combo)
    extras: list[list[int]] = []
    ex_raw = raw.get("extras")
    if isinstance(ex_raw, list):
        for ex in ex_raw:
            if _valid_six_combo(ex):
                extras.append(sorted(int(x) for x in ex))
            if len(extras) >= 2:
                break
    return combo, extras[:2]


def _store_weekly_pick(week_id_value: str, combo: list[int], extras: list[list[int]]) -> None:
    p = _weekly_pick_path()
    payload = {"week_id": week_id_value, "combo": combo, "extras": extras[:2]}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _fill_weekly_extras(
    draws: list[dict],
    week_id_value: str,
    main_combo: list[int],
    existing: list[list[int]],
) -> list[list[int]]:
    """주차 고정 시드로 미등장 조합 2개(메인·서로와 중복 없음)를 채운다."""
    seed = int(hashlib.sha256(week_id_value.encode("utf-8")).hexdigest(), 16) % (2**31 - 1)
    used = {frozenset(main_combo)} | {frozenset(x) for x in existing if _valid_six_combo(x)}
    out = [sorted(x) for x in existing if _valid_six_combo(x)][:2]
    if len(out) >= 2:
        return out[:2]
    picks, _, _ = recommend_never_drawn(draws, count=32, seed=seed + 1_000_003)
    for p in picks:
        fs = frozenset(p)
        if fs in used:
            continue
        used.add(fs)
        out.append(p)
        if len(out) >= 2:
            break
    return out[:2]


_this_week = _week_id(date.today())
best_combo, weekly_extras = _load_weekly_pick(_this_week)
if best_combo is None:
    # 주차별로만 바뀌도록 week_id 해시로 결정적 시드를 사용
    seed = int(hashlib.sha256(_this_week.encode("utf-8")).hexdigest(), 16) % (2**31 - 1)
    best_combo, _best_meta = best_never_drawn_combo(
        draws,
        max_attempts=20_000,
        seed=seed,
    )
    weekly_extras = []
    if best_combo:
        weekly_extras = _fill_weekly_extras(draws, _this_week, best_combo, [])
        _store_weekly_pick(_this_week, best_combo, weekly_extras)
elif len(weekly_extras) < 2:
    weekly_extras = _fill_weekly_extras(draws, _this_week, best_combo, weekly_extras)
    _store_weekly_pick(_this_week, best_combo, weekly_extras)

if best_combo:
    _balls_main_row = _lotto_balls_row_html(best_combo)
    _kw = (
        "display:inline-block;padding:0.12em 0.38em;margin:0 0.06em;border-radius:11px;"
        "background:linear-gradient(165deg,rgba(255,251,235,0.98),rgba(254,243,199,0.92));"
        "border:1px solid rgba(217,119,6,0.28);box-shadow:0 1px 2px rgba(180,83,9,0.12);"
        "font-weight:900;color:#7c2d12;letter-spacing:0.04em;"
    )
    _extra_lines = ""
    for i, ex in enumerate(weekly_extras[:2], start=1):
        _extra_lines += (
            f"<div style='margin-top:0.32rem;font-size:0.88rem;color:#92400e;font-weight:600;"
            f"display:flex;flex-wrap:wrap;align-items:center;justify-content:center;gap:0.45rem;'>"
            f"<span>보조 조합 {i}</span>"
            f"<span style='display:inline-flex;gap:0.35rem;flex-wrap:wrap;align-items:center;'>"
            f"{_lotto_balls_row_html(ex, size='sm')}</span></div>"
        )
    _extra_block = ""
    if _extra_lines:
        _extra_block = (
            "<div style='margin-top:0.45rem;padding-top:0.35rem;"
            "border-top:1px dashed rgba(217,119,6,0.25);'>"
            "<div style='font-size:0.92rem;color:#a16207;font-weight:700;'>"
            "같이 고르면 좋을 것 같은 조합</div>"
            f"{_extra_lines}</div>"
        )
    _wk_cat_l = f'<div style="position:absolute;left:4px;top:0.45rem;z-index:3;pointer-events:none;">{_praying_cat_svg_html(38)}</div>'
    _wk_cat_r = f'<div style="position:absolute;right:4px;top:0.45rem;z-index:3;pointer-events:none;">{_praying_cat_svg_html(38, flip=True)}</div>'
    st.markdown(
        f"""
<div style="position:relative;text-align:center;margin:0 0 1.1rem 0;padding:1.35rem 1rem 1.1rem;border-radius:18px;overflow:hidden;
  background:#ffffff;border:1px solid rgba(217,119,6,0.22);box-shadow:0 4px 18px rgba(245,158,11,0.12);min-height:12rem;">
  <div style="position:absolute;inset:0;z-index:1;background:linear-gradient(155deg,rgba(255,255,255,0.82) 0%,rgba(255,251,235,0.72) 50%,rgba(255,251,235,0.68) 100%);pointer-events:none;"></div>
  {_CAT_TL}{_CAT_TR}{_CAT_BL}{_CAT_BR}
  <div aria-hidden="true" style="position:absolute;inset:0;z-index:2;opacity:0.14;font-size:1.75rem;line-height:2.1rem;
    display:flex;flex-wrap:wrap;justify-content:center;align-content:flex-start;gap:0.35rem 0.5rem;padding:0.4rem 0.6rem;
    pointer-events:none;user-select:none;">{_LUCK_ICONS_BG}</div>
  <div style="position:absolute;inset:0;z-index:3;background:radial-gradient(ellipse 90% 70% at 50% 38%,rgba(255,255,255,0.55),transparent 72%);pointer-events:none;"></div>
  <div style="position:relative;z-index:5;">
    <p style="margin:0;font-size:1.45rem;font-weight:800;color:#7c2d12;letter-spacing:0.06em;
      text-shadow:0 1px 0 rgba(255,255,255,0.6);">당첨을 기원합니다</p>
    <p style="margin:0.55rem 0 0;font-size:1.05rem;color:#b45309;font-weight:600;">행운과 좋은 소식이 가득하길</p>
    <p style="margin:0.65rem 0 0;font-size:1.35rem;line-height:1.9;letter-spacing:0.15em;">{_LUCK_ICONS_ROW}</p>
    <div style="margin:1rem 0 0;padding:0.85rem 1.25rem 0.15rem;border-top:1px solid rgba(217,119,6,0.22);position:relative;min-height:8rem;">
      {_wk_cat_l}{_wk_cat_r}
      <div style="position:relative;z-index:4;">
  <div style="display:flex;justify-content:center;align-items:center;gap:10px;flex-wrap:wrap;">
    <span style="font-size:1.35rem;line-height:1;">🌟⭐🎯</span>
    <div style="font-size:1.35rem;line-height:1.35;text-shadow:0 1px 0 rgba(255,255,255,0.7);">
      <span style="font-weight:800;color:#b45309;">이번주</span>
      <span style="{_kw}">당첨</span>
      <span style="{_kw}">유력</span>
      <span style="{_kw}">숫자</span>
    </div>
    <span style="font-size:1.35rem;line-height:1;">🎯⭐🌟</span>
  </div>
  <div style="margin-top:0.4rem;font-size:1.02rem;color:#b45309;font-weight:700;">
    <span style="display:inline-block;padding:0.08em 0.35em;border-radius:8px;background:rgba(255,255,255,0.45);"
      >미등장 조합 후보</span>
    · <span style="display:inline-flex;align-items:center;gap:0.35rem;flex-wrap:wrap;justify-content:center;">{_balls_main_row}</span>
  </div>
  <div style="margin-top:0.35rem;font-size:0.9rem;color:#9a3412;font-weight:600;">
    빈도 가중(역대 당첨 6개 조합과 동일한 조합 제외) 기반 1순위 샘플
  </div>
  {_extra_block}
      </div>
    </div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        f"""
<div style="position:relative;text-align:center;margin:0 0 1.1rem 0;padding:1.35rem 1rem 1.1rem;border-radius:18px;overflow:hidden;
  background:#ffffff;border:1px solid rgba(217,119,6,0.22);box-shadow:0 4px 18px rgba(245,158,11,0.12);min-height:12rem;">
  <div style="position:absolute;inset:0;z-index:1;background:linear-gradient(155deg,rgba(255,255,255,0.82) 0%,rgba(255,251,235,0.72) 100%);pointer-events:none;"></div>
  {_CAT_TL}{_CAT_TR}{_CAT_BL}{_CAT_BR}
  <div aria-hidden="true" style="position:absolute;inset:0;z-index:2;opacity:0.14;font-size:1.75rem;line-height:2.1rem;
    display:flex;flex-wrap:wrap;justify-content:center;align-content:center;gap:0.35rem 0.5rem;padding:0.4rem 0.6rem;
    pointer-events:none;user-select:none;">{_LUCK_ICONS_BG}</div>
  <div style="position:absolute;inset:0;z-index:3;background:radial-gradient(ellipse 90% 70% at 50% 40%,rgba(255,255,255,0.55),transparent 72%);pointer-events:none;"></div>
  <div style="position:relative;z-index:5;">
    <p style="margin:0;font-size:1.45rem;font-weight:800;color:#7c2d12;letter-spacing:0.06em;
      text-shadow:0 1px 0 rgba(255,255,255,0.6);">당첨을 기원합니다</p>
    <p style="margin:0.55rem 0 0;font-size:1.05rem;color:#b45309;font-weight:600;">행운과 좋은 소식이 가득하길</p>
    <p style="margin:0.65rem 0 0;font-size:1.35rem;line-height:1.9;letter-spacing:0.15em;">{_LUCK_ICONS_ROW}</p>
    <div style="margin:1rem 0 0;padding:0.85rem 0.5rem 0;border-top:1px solid rgba(217,119,6,0.22);">
      <p style="margin:0;font-size:0.98rem;color:#9a3412;font-weight:600;">이번주 당첨 유력 조합을 생성하지 못했습니다. 다시 시도해 주세요.</p>
    </div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

st.markdown(
    f"""
<div style="position:relative;margin:0.4rem 0 0.5rem;padding:0.15rem 3rem 0.25rem;">
  <div style="position:absolute;left:0;top:50%;transform:translateY(-50%);z-index:0;pointer-events:none;">{_praying_cat_svg_html(42)}</div>
  <div style="position:absolute;right:0;top:50%;transform:translateY(-50%);z-index:0;pointer-events:none;">{_praying_cat_svg_html(42, flip=True)}</div>
  <h3 style="margin:0;text-align:center;position:relative;z-index:1;">지난 주 당첨 현황</h3>
</div>
""",
    unsafe_allow_html=True,
)
_cap = "동행복권·공개 CSV·보조 데이터를 합친 **가장 최근 회차** (매주 토요일 추첨)"
if latest.get("draw_date"):
    _cap += f" · 추첨일 **{latest['draw_date']}**"
st.caption(_cap)
nums = latest["numbers"]

_ball_row = "".join(_lotto_ball_html(n, slot_index=i) for i, n in enumerate(nums))
_ball_row += (
    "<span style='font-size:1.35rem;font-weight:700;opacity:0.55;padding:0 0.1rem;'>+</span>"
)
_ball_row += _lotto_ball_html(latest["bonus"], is_bonus=True)
st.markdown(
    f"""
<div style="position:relative;margin:0.35rem 0 0.15rem;padding:0.2rem 0;">
  <div style="position:absolute;left:2px;top:50%;transform:translateY(-50%);z-index:0;pointer-events:none;opacity:0.95;">
    {_praying_cat_svg_html(34)}</div>
  <div style="position:absolute;right:2px;top:50%;transform:translateY(-50%);z-index:0;pointer-events:none;opacity:0.95;">
    {_praying_cat_svg_html(34, flip=True)}</div>
  <div style="display:flex;align-items:center;gap:0.4rem;flex-wrap:wrap;justify-content:center;padding:0 2.75rem;position:relative;z-index:1;">
    {_ball_row}</div>
</div>
""",
    unsafe_allow_html=True,
)
st.caption(f"보너스 번호 (우측 회색) · **{latest['draw']}회차**")

if draw_sequence_has_gaps(draws):
    st.warning(
        "일부 회차 데이터가 비어 있어(네트워크·동행복권 API 차단 등) 번호가 연속되지 않습니다. "
        "한국 네트워크에서 다시 열거나 `data/lotto_supplement.json`을 갱신하면 전체 회차가 이어질 수 있습니다."
    )

if pre_tax is not None and winners is not None:
    rate = "22%" if pre_tax <= 300_000_000 else "33%"
    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("1등 당첨금 (세전, 1인당)", f"{pre_tax:,}원")
    with m2:
        st.metric(
            "1등 당첨금 (세후, 1인당)",
            f"{post_tax:,}원" if post_tax is not None else "—",
            help=f"복권 당첨금 세율 적용 추정(해당 건 {rate})",
        )
    with m3:
        st.metric("1등 당첨자 수", f"{winners:,}명")
    st.caption(
        "세후 금액은 **복권 당첨금**에 대한 세율(3억 원 이하 22%, 초과 33%)을 1인당 세전 금액 전체에 적용한 **추정치**입니다. "
        "실제 세액·공제는 국세청 기준을 따릅니다."
    )
    if post_tax is not None and post_tax > 0:
        if "lotto_mega_apt_label" not in st.session_state:
            st.session_state.lotto_mega_apt_label = _pick_random_seoul_mega_apt_label()
        if "lotto_spending_bundle" not in st.session_state:
            st.session_state.lotto_spending_bundle = _pick_random_spending_bundle()
        _b = st.session_state.lotto_spending_bundle
        if not isinstance(_b, dict) or "apt" not in _b:
            st.session_state.lotto_spending_bundle = _pick_random_spending_bundle()
            _b = st.session_state.lotto_spending_bundle
        _sp_h, _sp_b = st.columns([4.2, 1])
        with _sp_h:
            st.markdown("##### 실수령금액으로 살 수 있는 것(참고 시세)")
        with _sp_b:
            if st.button(
                "새로고침",
                key="lotto_spending_refresh",
                use_container_width=True,
                help="아파트 단지명·아파트 실사 이미지와 차·가방·치킨 참고 품목을 다시 무작위로 골라 표시합니다.",
            ):
                st.session_state.lotto_mega_apt_label = _pick_random_seoul_mega_apt_label()
                st.session_state.lotto_spending_bundle = _pick_random_spending_bundle()
                # 새로고침 시에도 4개 항목 중 1개를 랜덤으로 재선택
                st.session_state.lotto_spending_luck_key = random.choice(
                    ("apt", "car", "bag", "chicken")
                )
                st.rerun()
        _ap_krw, _ap_note = _cached_apt_price_32pye(
            st.session_state.lotto_mega_apt_label,
            get_apt_trade_ref_key(),
        )
        st.markdown(
            spending_power_after_tax_html(
                post_tax,
                apt_label=st.session_state.lotto_mega_apt_label,
                apt_price_krw=_ap_krw,
                apt_price_note=_ap_note,
                apt_photo=_b["apt"],
                car=_b["car"],
                bag=_b["bag"],
                chicken=_b["chicken"],
            ),
            unsafe_allow_html=True,
        )
        st.caption(
            "**아파트** : 서울 **2천 세대 이상** 대규모 단지에서 단지명을 무작위로 골라 표시합니다. "
            "시세는 **2025년 12월~2026년 3월** 계약 구간 후보 중 **가장 최근 거래월**을 적용한 **전용 약 84㎡(32평대)** 근접 "
            "아파트 매매 실거래 **중앙값**이며, "
            "[서울 열린데이터광장·서울시 부동산 실거래가 정보]"
            "(https://data.seoul.go.kr/dataList/OA-21275/S/1/datasetView.do) "
            "Open API(`tbLnOpendataRtmsV`) 기준입니다.\n\n"
            "**차·가방·치킨** : 각각 참고 시세 풀에서 무작위로 고릅니다. "
            "**새로고침** 시 아파트 단지명·아파트 실사 이미지와 함께 바뀝니다.\n\n"
            "**가격 안내** : 시점·지역·옵션·메뉴에 따라 크게 달라질 수 있습니다.\n\n"
            "**그리드 사진** : Unsplash 실촬영(단지·건축·상품 등) 참고 이미지이며, "
            "표시 중인 단지·매물·제품과 같지 않을 수 있습니다."
        )
else:
    st.info("이 데이터 소스에서는 1등 당첨금·당첨자 수를 읽지 못했습니다. 당첨번호만 표시합니다.")

st.markdown(
    "[동행복권 공식 사이트](https://www.dhlottery.co.kr/) — 당첨 조회, 구매, 당첨금 지급 안내"
)

st.markdown(
    f"""
<div style="position:relative;margin:0.35rem 0 0;padding:0.1rem 2.75rem 0;">
  <div style="position:absolute;left:0;top:50%;transform:translateY(-50%);pointer-events:none;">{_praying_cat_svg_html(36)}</div>
  <div style="position:absolute;right:0;top:50%;transform:translateY(-50%);pointer-events:none;">{_praying_cat_svg_html(36, flip=True)}</div>
  <h3 style="margin:0;text-align:center;">당첨 6개 조합 이력 조회</h3>
</div>
""",
    unsafe_allow_html=True,
)
st.caption(
    "1~45 중 **서로 다른 숫자 6개**를 입력하면, 그 조합이 역대 **당첨번호 6개**와 "
    "완전히 일치한 적이 있는지 확인합니다 (순서 무관)."
)
hdr_hist = st.columns(6)
for i in range(6):
    with hdr_hist[i]:
        st.caption(f"번호 {i + 1}")
combo_cols_hist = st.columns(6)
_defaults_hist = [3, 10, 14, 15, 23, 24]
combo_vals_hist: list[int] = []
for i in range(6):
    with combo_cols_hist[i]:
        combo_vals_hist.append(
            st.number_input(
                f"n{i}",
                min_value=1,
                max_value=45,
                value=_defaults_hist[i],
                step=1,
                key=f"lotto_combo_n{i}",
                label_visibility="collapsed",
            )
        )

if len(set(combo_vals_hist)) != 6:
    st.warning("6개 번호는 **서로 달라야** 합니다. 중복된 숫자를 바꿔 주세요.")
else:
    hits_hist = combo_drawing_matches(draws, combo_vals_hist)
    _sorted_hist = sorted(combo_vals_hist)
    st.markdown(
        "<div style='display:flex;align-items:center;gap:0.5rem;flex-wrap:wrap;'>"
        "<span style='font-weight:700;'>조합</span>"
        f"{_lotto_balls_row_html(_sorted_hist)}</div>",
        unsafe_allow_html=True,
    )
    if not hits_hist:
        st.info("이 조합은 역대 데이터에서 **당첨 6개와 일치한 회차가 없습니다**.")
    else:
        st.success(f"당첨 이력 **{len(hits_hist)}**건이 있습니다.")
        df_hist = pd.DataFrame(hits_hist).sort_values("draw", ascending=False)
        df_hist = df_hist.rename(
            columns={
                "draw": "회차",
                "draw_date": "추첨일",
                "first_prize_pre_tax_krw": "1등 당첨금(세전, 1인당)",
                "first_prize_winners": "1등 당첨자 수",
            }
        )
        _cols = ["추첨일", "회차", "1등 당첨금(세전, 1인당)", "1등 당첨자 수"]
        df_hist = df_hist[[c for c in _cols if c in df_hist.columns]]

        if "회차" in df_hist.columns:
            df_hist["회차"] = df_hist["회차"].map(
                lambda x: f"{int(x)}회" if x is not None and not (isinstance(x, float) and pd.isna(x)) else "—"
            )

        def _fmt_prize(v) -> str:
            if v is None or (isinstance(v, float) and pd.isna(v)):
                return "—"
            try:
                return f"{int(v):,}원"
            except (TypeError, ValueError):
                return "—"

        def _fmt_winners(v) -> str:
            if v is None or (isinstance(v, float) and pd.isna(v)):
                return "—"
            try:
                return f"{int(v):,}명"
            except (TypeError, ValueError):
                return "—"

        if "1등 당첨금(세전, 1인당)" in df_hist.columns:
            df_hist["1등 당첨금(세전, 1인당)"] = df_hist["1등 당첨금(세전, 1인당)"].map(_fmt_prize)
        if "1등 당첨자 수" in df_hist.columns:
            df_hist["1등 당첨자 수"] = df_hist["1등 당첨자 수"].map(_fmt_winners)
        st.dataframe(df_hist, use_container_width=True, hide_index=True)

st.divider()
st.markdown(
    f"""
<div style="display:flex;align-items:center;justify-content:center;gap:0.75rem;flex-wrap:wrap;margin:0.25rem 0 0.35rem;">
  <span style="flex-shrink:0;line-height:0;">{_praying_cat_svg_html(44)}</span>
  <h1 style="margin:0;font-size:clamp(1.35rem,2.6vw,1.85rem);">🎱 로또 6/45 번호 추천</h1>
  <span style="flex-shrink:0;line-height:0;">{_praying_cat_svg_html(44, flip=True)}</span>
</div>
""",
    unsafe_allow_html=True,
)
st.caption(
    "역대 당첨번호(공개 CSV)를 불러와 출현 빈도를 분석하고, "
    "자주 나온 번호에 가중을 둔 조합 중 **과거에 당첨된 적 없는 6개 조합**을 추천합니다."
)
st.success(f"역대 **{len(draws)}**회차 데이터를 불러왔습니다.")

with st.expander("참고 안내"):
    st.markdown(
        "- **CSV**(GitHub) + **동행복권 JSON API**(가능 시) + **`data/lotto_supplement.json`**(보조)로 최신 회차를 맞춥니다. "
        "API가 막히면 보조 JSON만으로 최신 회차를 덧붙일 수 있으며, 중간 회차가 비면 위 경고가 뜰 수 있습니다.\n"
        "- 로또는 **무작위 추첨**이므로, 빈도 분석은 참고용이며 당첨을 보장하지 않습니다.\n"
        "- 복권 과몰입 예방: [동행복권 건전한 복권](https://www.dhlottery.co.kr/)"
    )

freq = build_frequency(draws)
n_draws = len(draws)

col_left, col_right = st.columns([2.2, 1.3])

with col_left:
    st.markdown(
        f"""
<div style="position:relative;padding:0 0 0.4rem 0;margin-bottom:0.15rem;">
  <span style="position:absolute;left:0;top:-2px;line-height:0;opacity:0.92;">{_praying_cat_svg_html(30)}</span>
  <span style="position:absolute;right:0;top:-2px;line-height:0;opacity:0.92;">{_praying_cat_svg_html(30, flip=True)}</span>
  <h3 style="margin:0;padding-left:2.1rem;padding-right:2.1rem;">미등장 조합 추천 (빈도 가중)</h3>
</div>
""",
        unsafe_allow_html=True,
    )

    if "lotto_seed_hidden" not in st.session_state:
        st.session_state.lotto_seed_hidden = random.randint(1, 2**31 - 1)

    n_rec = 5
    if st.button("다시 추천", type="primary", use_container_width=True):
        st.session_state.lotto_seed_hidden = random.randint(1, 2**31 - 1)
        # 이번주에 사러가는 항목(아파트/차/가방/치킨)을 랜덤으로 재선택
        st.session_state.lotto_spending_luck_key = random.choice(
            ("apt", "car", "bag", "chicken")
        )
        st.rerun()

    seed_val = int(st.session_state.lotto_seed_hidden)
    picks, _, meta = recommend_never_drawn(draws, count=n_rec, seed=seed_val)
    st.caption(
        f"시도 횟수: {meta['attempts']:,} · "
        f"역대 고유 조합 수: {meta['historical_unique_combos']:,}"
    )

    if len(picks) < n_rec:
        st.warning(
            f"5개 중 {len(picks)}개만 찾았습니다. **다시 추천**을 눌러 보세요."
        )

    for i, combo in enumerate(picks, start=1):
        st.markdown(
            f"<div style='display:flex;align-items:center;gap:0.45rem;flex-wrap:wrap;margin:0.25rem 0;'>"
            f"<span style='font-weight:800;min-width:1.75rem;color:#7c2d12;'>{i}.</span>"
            f"{_lotto_balls_row_html(combo)}</div>",
            unsafe_allow_html=True,
        )

    st.caption(
        "각 조합은 과거 당첨 6개 조합과 일치하지 않으며, "
        "출현 횟수가 많을수록 뽑힐 가중치가 커집니다."
    )

    # 실수령 구매력 그리드와 동일 번들에서 아파트·차·가방·치킨 중 1종 — 이미지 왼쪽, 명칭·문구 오른쪽
    if "lotto_spending_bundle" not in st.session_state:
        st.session_state.lotto_spending_bundle = _pick_random_spending_bundle()
    _sp_luck = st.session_state.lotto_spending_bundle
    _luck_keys = ("apt", "car", "bag", "chicken")
    if "lotto_spending_luck_key" not in st.session_state:
        # 첫 진입 시에도 4개 중 1개를 랜덤으로 선택
        st.session_state.lotto_spending_luck_key = random.choice(_luck_keys)
    _lk = st.session_state.lotto_spending_luck_key
    if _lk == "apt":
        _luck_url, _luck_alt = _sp_luck["apt"]
        if "lotto_mega_apt_label" not in st.session_state:
            st.session_state.lotto_mega_apt_label = _pick_random_seoul_mega_apt_label()
        _luck_name = st.session_state.lotto_mega_apt_label
    else:
        _lt = _sp_luck[_lk]
        _luck_url, _luck_alt = _lt[2], _lt[3]
        _luck_name = _lt[0]
    _lu = html.escape(_luck_url, quote=True)
    _la = html.escape(_luck_alt)
    _ln = html.escape(str(_luck_name))
    st.markdown(
        f'<div style="margin:1rem 0 0.85rem 0;width:80%;max-width:100%;'
        f'display:flex;flex-direction:row;align-items:center;gap:1rem 1.1rem;flex-wrap:wrap;'
        f'padding:0.85rem 0.9rem 1rem;border-radius:16px;'
        f'border:1px solid rgba(217,119,6,0.22);background:rgba(255,251,235,0.55);box-sizing:border-box;">'
        f'<div style="flex:0 0 auto;width:min(46%,400px);min-width:280px;max-width:440px;">'
        f'<img src="{_lu}" alt="{_la}" loading="lazy" decoding="async" '
        f'style="width:100%;height:auto;aspect-ratio:1;object-fit:cover;'
        f'border-radius:14px;border:1px solid rgba(217,119,6,0.15);display:block;'
        f'background:#f8fafc;"/>'
        f"</div>"
        f'<div style="flex:1;min-width:min(100%,200px);text-align:left;align-self:center;">'
        f'<p style="margin:0 0 0.55rem;font-size:1.96rem;font-weight:700;color:#444;'
        f'line-height:1.35;word-break:keep-all;">{_ln}</p>'
        f'<p style="margin:0;font-size:2.1rem;font-weight:700;color:#9a3412;'
        f'line-height:1.45;letter-spacing:-0.02em;">다음주에 사러간다</p>'
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    _cat_uri = _get_cat_cutout_data_uri_if_available()
    if _cat_uri:
        st.markdown(_cat_cutout_large_html(_cat_uri), unsafe_allow_html=True)

with col_right:
    st.markdown(
        f"""
<div style="position:relative;padding:0 0 0.4rem 0;margin-bottom:0.15rem;">
  <span style="position:absolute;left:0;top:-2px;line-height:0;opacity:0.92;">{_praying_cat_svg_html(30)}</span>
  <span style="position:absolute;right:0;top:-2px;line-height:0;opacity:0.92;">{_praying_cat_svg_html(30, flip=True)}</span>
  <h3 style="margin:0;padding-left:2.1rem;padding-right:2.1rem;text-align:right;">생년월일로 추천</h3>
</div>
""",
        unsafe_allow_html=True,
    )
    birth = st.date_input("생년월일", value=date(1990, 1, 1))
    if birth:
        birth_combo = extract_combo_from_birthdate(birth)
        if len(birth_combo) == 6:
            st.markdown(
                "<div style='display:flex;align-items:center;justify-content:flex-end;flex-wrap:nowrap;gap:0.3rem;"
                "overflow-x:auto;width:100%;-webkit-overflow-scrolling:touch;'>"
                f"{_lotto_balls_row_html(birth_combo, size='sm')}</div>",
                unsafe_allow_html=True,
            )
            hits = combo_drawing_matches(draws, birth_combo)
            if not hits:
                st.success("이 조합은 역대 당첨 6개와 **일치한 적이 없습니다**.")
            else:
                st.warning(f"이 조합은 역대 당첨 6개와 **{len(hits)}회** 일치합니다.")
        else:
            st.info("생년월일로부터 조합을 만들지 못했습니다.")

    st.divider()
    st.markdown("##### GPT 번호 추천 챗봇")
    st.caption(
        "입력한 내용을 바탕으로 **6개 번호**를 제안합니다. "
        "아래에 API 키를 넣거나, `.streamlit/secrets.toml`의 `OPENAI_API_KEY`, 환경 변수 `OPENAI_API_KEY` 중 하나를 사용할 수 있습니다."
    )

    _sec_key = ""
    try:
        _sec_key = (st.secrets.get("OPENAI_API_KEY") or "").strip()
    except Exception:
        _sec_key = ""
    _env_key = os.environ.get("OPENAI_API_KEY", "").strip()
    _expander_open = not (_sec_key or _env_key)

    with st.expander("OpenAI API 키 입력", expanded=_expander_open):
        st.text_input(
            "API 키",
            type="password",
            key="lotto_openai_key_input",
            placeholder="sk-... (여기에 붙여 넣기)",
            help="이 브라우저 세션에서만 사용됩니다. 공용 PC에서는 사용 후 브라우저를 닫거나 키를 지우세요.",
        )
        st.caption(
            "우선순위: **이 입력란** → `secrets.toml` → 환경 변수. "
            "입력란을 비우면 자동으로 secrets/환경 변수를 씁니다."
        )

    _ui_key = (st.session_state.get("lotto_openai_key_input") or "").strip()
    _oa_key = _ui_key or _sec_key or _env_key or None

    if "lotto_gpt_messages" not in st.session_state:
        st.session_state.lotto_gpt_messages = []

    if not _oa_key:
        st.info("OpenAI API 키를 **위 입력란**에 넣거나, secrets / 환경 변수로 설정한 뒤 이용해 주세요.")

    for _gm in st.session_state.lotto_gpt_messages:
        with st.chat_message(_gm["role"]):
            st.markdown(_gm["content"])
            if _gm.get("numbers"):
                st.markdown(
                    "<div style='display:flex;flex-wrap:wrap;gap:0.35rem;align-items:center;'>"
                    f"{_lotto_balls_row_html(_gm['numbers'])}</div>",
                    unsafe_allow_html=True,
                )
                if _gm["role"] == "assistant":
                    _gh = combo_drawing_matches(draws, _gm["numbers"])
                    if not _gh:
                        st.caption("이 조합은 역대 당첨 6개와 일치한 회차가 **없습니다**.")
                    else:
                        st.caption(f"역대 당첨 6개와 **{len(_gh)}회** 일치합니다.")

    if _oa_key:
        _prior: list[dict[str, str]] = []
        for _m in st.session_state.lotto_gpt_messages:
            if _m.get("role") in ("user", "assistant") and _m.get("content"):
                _prior.append({"role": _m["role"], "content": str(_m["content"])})

        if _user_chat := st.chat_input("행운을 담아 메시지를 입력하세요", key="lotto_gpt_chat_input"):
            with st.spinner("GPT가 메시지를 반영해 번호를 고르는 중…"):
                _nums, _comment, _err = gpt_recommend_lotto_numbers(
                    _oa_key,
                    user_message=_user_chat,
                    prior_turns=_prior,
                )
            st.session_state.lotto_gpt_messages.append({"role": "user", "content": _user_chat})
            st.session_state.lotto_gpt_messages.append(
                {"role": "assistant", "content": _comment, "numbers": _nums}
            )
            st.rerun()

st.markdown(
    f"""
<div style="position:relative;margin:0.5rem 0 0.15rem;padding:0.1rem 2.75rem 0;">
  <div style="position:absolute;left:0;top:50%;transform:translateY(-50%);pointer-events:none;">{_praying_cat_svg_html(34)}</div>
  <div style="position:absolute;right:0;top:50%;transform:translateY(-50%);pointer-events:none;">{_praying_cat_svg_html(34, flip=True)}</div>
  <h3 style="margin:0;text-align:center;position:relative;z-index:1;">번호별 출현 비율 (상/하위 10개)</h3>
</div>
""",
    unsafe_allow_html=True,
)
st.caption(
    "비율(%) = 해당 번호가 **당첨 6개**에 포함된 횟수 ÷ (전체 회차 × 6) × 100. "
    "보너스 번호 출현은 빈도에 포함하지 않습니다. "
    "왼쪽은 상위 10개, 오른쪽은 하위 10개입니다."
)

top_rows_all = freq_top_percent(freq, draws_count=n_draws, top_k=45)
top_rows = top_rows_all[:10]
bottom_rows = top_rows_all[-10:]
bottom_rows_sorted = sorted(bottom_rows, key=lambda x: x[1])  # pct 오름차순

col_top, col_bottom = st.columns([1, 1])
with col_top:
    df_top = pd.DataFrame(
        [
            {"번호": n, "출현 비율(%)": round(pct, 2), "출현 횟수": c}
            for n, pct, c in top_rows
        ]
    )
    fig_freq = px.bar(
        df_top,
        x="번호",
        y="출현 비율(%)",
        text=df_top["출현 비율(%)"].apply(lambda v: f"{v:.2f}%"),
        title="출현 비율 상위 10개 번호",
        category_orders={"번호": [n for n, _, _ in top_rows]},
    )
    fig_freq.update_traces(textposition="outside")
    fig_freq.update_layout(
        height=420,
        yaxis_title="출현 비율 (%)",
        bargap=0.05,
        bargroupgap=0.0,
        xaxis=dict(
            type="category",
            title="번호",
            categoryorder="array",
            categoryarray=[n for n, _, _ in top_rows],
        ),
        margin=dict(l=20, r=10, t=60, b=20),
    )
    st.plotly_chart(fig_freq, use_container_width=True)

with col_bottom:
    df_bottom = pd.DataFrame(
        [
            {"번호": n, "출현 비율(%)": round(pct, 2), "출현 횟수": c}
            for n, pct, c in bottom_rows_sorted
        ]
    )
    bottom_x_order = [n for n, _, _ in bottom_rows_sorted]
    fig_bottom = px.bar(
        df_bottom,
        x="번호",
        y="출현 비율(%)",
        text=df_bottom["출현 비율(%)"].apply(lambda v: f"{v:.2f}%"),
        title="출현 비율 하위 10개 번호",
        category_orders={"번호": bottom_x_order},
        color_discrete_sequence=["#dc2626"],
    )
    fig_bottom.update_traces(textposition="outside")
    fig_bottom.update_layout(
        height=420,
        yaxis_title="출현 비율 (%)",
        bargap=0.05,
        bargroupgap=0.0,
        showlegend=False,
        xaxis=dict(
            type="category",
            title="번호",
            categoryorder="array",
            categoryarray=bottom_x_order,
        ),
        margin=dict(l=20, r=10, t=60, b=20),
    )
    st.plotly_chart(fig_bottom, use_container_width=True)
