"""
애니메이션·영화·드라마 추천 페이지

- 상단 필터: 콘텐츠 유형, 제작국가, 장르, 연령, 제작년도, Rotten Tomatoes(토마토미터) 구간, 원작유무, 실사, 시청 플랫폼, 제목 검색, 해시태그 검색
- 추천 10개 고정 표시
- 표지: 애니메이션은 Jikan, 영화·드라마는 Wikipedia 썸네일(웹) + 로컬 캐시(anime_poster_cache.json)
- 해시태그·시청 플랫폼은 버튼 클릭으로 해당 조건으로 필터(해시태그는 가로 나열·내용 너비 배지)
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from media_posters import fetch_poster_unified, get_cached_poster_only


CATALOG_PATH = Path(__file__).resolve().parents[1] / "anime_catalog.json"
RECOMMEND_N = 10
CONTENT_TYPES = ["애니메이션", "영화", "드라마"]

# 카탈로그의 플랫폼 표기명 → 파비콘 조회용 도메인 (Google s2 favicons)
_PLATFORM_FAVICON_DOMAIN: dict[str, str] = {
    "넷플릭스": "www.netflix.com",
    "티빙": "www.tving.com",
    "디즈니+": "www.disneyplus.com",
    "애플TV+": "www.apple.com",
    "웨이브": "www.wavve.com",
    "애니플러스(국내)": "www.aniplus.co.kr",
}


def _platform_favicon_url(label: str) -> str | None:
    """플랫폼 이름 왼쪽에 붙일 작은 아이콘 URL. 알 수 없으면 None."""
    s = (label or "").strip()
    if not s:
        return None
    if s in _PLATFORM_FAVICON_DOMAIN:
        dom = _PLATFORM_FAVICON_DOMAIN[s]
    else:
        dom = None
        for key, d in _PLATFORM_FAVICON_DOMAIN.items():
            if key in s:
                dom = d
                break
        if dom is None:
            return None
    return f"https://www.google.com/s2/favicons?domain={dom}&sz=64"


def _render_platform_icon_chip(label: str) -> None:
    """플랫폼 칩 안 왼쪽: 작은 아이콘(명칭 버튼과 같은 줄 높이에 맞춤)."""
    u = _platform_favicon_url(label)
    alt = html.escape(label or "OTT")
    if u:
        st.markdown(
            f'<div style="display:flex;align-items:center;justify-content:center;line-height:0;">'
            f'<img src="{html.escape(u)}" width="22" height="22" alt="{alt}" '
            'style="border-radius:6px;object-fit:contain;box-shadow:0 1px 2px rgba(15,23,42,0.1);'
            'background:#fff;padding:1px;" />'
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div style="display:flex;align-items:center;justify-content:center;line-height:0;">'
            '<div style="width:22px;height:22px;background:linear-gradient(135deg,#e2e8f0,#cbd5e1);'
            'border-radius:6px;"></div>'
            "</div>",
            unsafe_allow_html=True,
        )


def _platform_chip_clickable(label: str, *, key: str, help_text: str) -> None:
    """아이콘과 플랫폼명을 하나의 테두리 칩 안에 한 줄로 배치(내용 너비는 CSS로 fit)."""
    with st.container(border=True):
        ic, bt = st.columns([1, 5])
        with ic:
            _render_platform_icon_chip(label)
        with bt:
            if st.button(
                label,
                key=key,
                type="secondary",
                use_container_width=False,
                help=help_text,
            ):
                st.session_state.platform_ms = [label]
                st.rerun()


def _load_catalog() -> pd.DataFrame:
    if not CATALOG_PATH.exists():
        raise FileNotFoundError(f"anime_catalog.json을 찾지 못했습니다: {CATALOG_PATH}")
    raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    df = pd.DataFrame(raw)
    if df.empty:
        raise ValueError("anime_catalog.json이 비어 있습니다.")
    return df


def _safe_float(x: Any) -> float | None:
    try:
        return float(x)
    except Exception:
        return None


def _normalize_hashtag_tokens(text: str) -> list[str]:
    if not text or not str(text).strip():
        return []
    parts = re.split(r"\s+", str(text).strip())
    out: list[str] = []
    for p in parts:
        t = p.strip()
        if not t:
            continue
        if t.startswith("#"):
            t = t[1:]
        t = t.strip().lower()
        if t:
            out.append(t)
    return out


def _norm_tag(t: str) -> str:
    s = str(t).strip().lower()
    if s.startswith("#"):
        s = s[1:]
    return s.strip()


def _slug_key_fragment(s: str, *, max_len: int = 40) -> str:
    t = re.sub(r"[^a-zA-Z0-9]+", "_", str(s)).strip("_")
    if not t:
        t = "x"
    return t[:max_len]


def _cast_as_hashtag_strings(row: pd.Series) -> list[str]:
    out: list[str] = []
    for c in row.get("cast") or []:
        if not isinstance(c, str) or not c.strip():
            continue
        t = c.strip()
        out.append(t if t.startswith("#") else f"#{t}")
    return out


def _merged_display_tags(row: pd.Series) -> list[str]:
    base = [t for t in (row.get("hashtags") or []) if isinstance(t, str) and t.strip()]
    seen = {_norm_tag(t) for t in base}
    for h in _cast_as_hashtag_strings(row):
        if _norm_tag(h) in seen:
            continue
        seen.add(_norm_tag(h))
        base.append(h)
    return base


def _row_matches_hashtag_query(row: pd.Series, tokens: list[str]) -> bool:
    if not tokens:
        return True

    norm_tags = [_norm_tag(x) for x in (row.get("hashtags") or []) if isinstance(x, str)]
    for c in row.get("cast") or []:
        if isinstance(c, str) and c.strip():
            norm_tags.append(_norm_tag(c))
    title = str(row.get("title", "") or "").lower()
    alt = str(row.get("alt_title", "") or "").lower()

    for raw in tokens:
        tok = _norm_tag(raw)
        if not tok:
            continue
        hit = (
            any(tok in nt or nt in tok for nt in norm_tags)
            or (tok in title)
            or (tok in alt)
        )
        if not hit:
            return False
    return True


def _row_in_rt_range(row: pd.Series, rt_lo: int, rt_hi: int) -> bool:
    """토마토미터 구간. (0,100) 전체이면 미기록(NaN)도 통과."""
    if rt_lo == 0 and rt_hi == 100:
        return True
    v = _safe_float(row.get("rt_tomatometer"))
    if v is None:
        return False
    return rt_lo <= v <= rt_hi


def _row_matches_platforms(row: pd.Series, allowed: set[str] | None) -> bool:
    """작품의 platforms와 선택한 플랫폼 집합이 한 개 이상 겹치면 통과. allowed가 None이면 필터 없음."""
    if allowed is None:
        return True
    if not allowed:
        return True
    plats = row.get("platforms") or []
    plats = {str(p).strip() for p in plats if isinstance(p, str) and str(p).strip()}
    return bool(plats & allowed)


def _score_one(
    row: pd.Series,
    *,
    selected_genres: set[str],
    age_group: str,
    original_mode: str,
    allowed_countries: set[str] | None,
) -> float:
    if bool(row.get("adult", False)):
        return float("-inf")

    country = str(row.get("country", "") or "").strip()
    if allowed_countries is not None and country and country not in allowed_countries:
        return float("-inf")

    score = 0.0

    genres = set(row.get("genres") or [])
    if selected_genres:
        overlap = len(genres & selected_genres)
        score += overlap * 3.0
        if overlap == len(selected_genres):
            score += 3.0

    if age_group and age_group != "상관없음":
        if str(row.get("age_group")) == age_group:
            score += 5.0
        else:
            score -= 1.0

    if original_mode and original_mode != "상관없음":
        has_original = bool(row.get("has_original", False))
        want_original = original_mode == "원작 있음"
        if has_original == want_original:
            score += 4.0
        else:
            score -= 0.5

    eps = _safe_float(row.get("episodes_est"))
    if eps is not None:
        score += min(eps, 100) / 100.0

    rt = _safe_float(row.get("rt_tomatometer"))
    if rt is not None:
        score += min(rt, 100.0) / 100.0 * 0.5

    return score


def _platform_row_column_weights(labels: list[str]) -> list[int]:
    """플랫폼명 길이에 비례한 열 가중치(칩이 글자 수에 맞게 들어가도록)."""
    return [max(4, len(p) + 3) for p in labels]


def _platform_badges_clickable(platforms: list[str], *, row_id: str, key_suffix: str = "") -> None:
    badges = [p for p in platforms if isinstance(p, str) and p.strip()]
    if not badges:
        st.caption("플랫폼 정보 없음")
        return

    per_row = 10
    for start in range(0, len(badges), per_row):
        chunk = badges[start : start + per_row]
        cols = st.columns(_platform_row_column_weights(chunk))
        for j, p in enumerate(chunk):
            with cols[j]:
                safe_key = f"pf_{row_id}{key_suffix}_{start}_{j}"
                _platform_chip_clickable(
                    p,
                    key=safe_key,
                    help_text="클릭 시 이 플랫폼만 보도록 필터",
                )


def _hashtag_badges_clickable(tags: list[str], *, row_id: str, key_suffix: str = "") -> None:
    cleaned = [t for t in tags if isinstance(t, str) and t.strip()]
    if not cleaned:
        return
    # 고정 개수 기준으로 한 줄에 순서대로 배치(넘치면 다음 줄, 다음 줄도 왼쪽부터)
    per_row = 12
    for start in range(0, len(cleaned), per_row):
        chunk = cleaned[start : start + per_row]
        row_key = (
            f"htagrow_{_slug_key_fragment(str(row_id))}_"
            f"{_slug_key_fragment(str(key_suffix))}_{start}"
        )
        with st.container(key=row_key, horizontal_alignment="left"):
            cols = st.columns(len(chunk))
            for j, t in enumerate(chunk):
                with cols[j]:
                    safe_key = f"ht_{row_id}{key_suffix}_{start}_{j}"
                    if st.button(
                        t,
                        key=safe_key,
                        use_container_width=False,
                        help="클릭 시 이 해시태그로 검색",
                    ):
                        st.session_state.hashtag_query = _norm_tag(t)
                        st.session_state.hashtag_pick = []
                        st.rerun()


def _summary_clamped_block(text: str, *, max_lines: int = 5) -> None:
    s = (text or "").replace("\r", "").strip()
    if not s:
        return
    esc = html.escape(s)
    st.markdown(
        f"""
        <div style="
          overflow:hidden;
          display:-webkit-box;
          -webkit-box-orient:vertical;
          -webkit-line-clamp:{max_lines};
          line-height:1.55;
          max-height:calc(1.55em * {max_lines});
          font-size:0.95rem;
          color:#1e293b;
          white-space:pre-line;
        ">{esc}</div>
        """,
        unsafe_allow_html=True,
    )


def _cover_image(cover_url: str, title: str) -> None:
    if cover_url and isinstance(cover_url, str) and cover_url.strip().startswith("http"):
        st.image(cover_url, use_container_width=True)
    else:
        st.image(
            "https://placehold.co/220x320/png?text=NO%20COVER",
            caption=f"{title} 표지 로딩 실패/없음",
            use_container_width=True,
        )


def _resolve_cover_url(row: pd.Series) -> str:
    existing = str(row.get("cover_url", "") or "").strip()
    if existing.startswith("http"):
        return existing

    aid = str(row.get("id", "") or "")
    cached = get_cached_poster_only(aid)
    if cached.startswith("http"):
        return cached

    alt = str(row.get("alt_title", "") or "").strip()
    title = str(row.get("title", "") or "").strip()
    ct = str(row.get("content_type", "") or "애니메이션").strip()
    err: list[str] = []
    return fetch_poster_unified(aid, ct, alt, title, last_error=err)


def _norm_related_list(x: Any) -> list[str]:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return []
    if isinstance(x, list):
        return [str(i).strip() for i in x if i is not None and str(i).strip()]
    return []


def _similarity_score(anchor: pd.Series, other: pd.Series) -> float:
    """카탈로그 메타데이터 기반 유사도(점수 높을수록 유사)."""
    if str(anchor.get("id")) == str(other.get("id")):
        return float("-inf")

    score = 0.0
    oid = str(other.get("id"))
    aid = str(anchor.get("id"))

    r_a = set(_norm_related_list(anchor.get("related_ids")))
    r_o = set(_norm_related_list(other.get("related_ids")))
    if oid in r_a:
        score += 120.0
    if aid in r_o:
        score += 90.0

    sk_a = str(anchor.get("series_key") or "").strip()
    sk_o = str(other.get("series_key") or "").strip()
    if sk_a and sk_a == sk_o:
        score += 85.0

    ip_a = str(anchor.get("ip_key") or "").strip()
    ip_o = str(other.get("ip_key") or "").strip()
    if ip_a and ip_a == ip_o:
        score += 55.0
        # 같은 IP인데 매체가 다르면(애니↔실사 등) 추가 가산
        if str(anchor.get("content_type")) != str(other.get("content_type")):
            score += 30.0

    g1 = set(anchor.get("genres") or [])
    g2 = set(other.get("genres") or [])
    score += float(len(g1 & g2)) * 5.0

    if str(anchor.get("country")) == str(other.get("country")):
        score += 4.0
    if str(anchor.get("content_type")) == str(other.get("content_type")):
        score += 3.0

    y1, y2 = anchor.get("year"), other.get("year")
    if pd.notna(y1) and pd.notna(y2):
        score += max(0.0, 6.0 - min(abs(float(y1) - float(y2)), 6.0))

    h1 = {_norm_tag(x) for x in (anchor.get("hashtags") or []) if isinstance(x, str)}
    h2 = {_norm_tag(x) for x in (other.get("hashtags") or []) if isinstance(x, str)}
    score += float(len(h1 & h2)) * 2.0

    c1 = {_norm_tag(x) for x in (anchor.get("cast") or []) if isinstance(x, str)}
    c2 = {_norm_tag(x) for x in (other.get("cast") or []) if isinstance(x, str)}
    score += float(len(c1 & c2)) * 6.0

    return score


def _find_similar_rows(
    anchor: pd.Series,
    pool: pd.DataFrame,
    *,
    exclude_ids: set[str],
    k: int = 8,
) -> pd.DataFrame:
    if pool.empty:
        return pool.iloc[0:0].copy()
    scored: list[tuple[float, pd.Series]] = []
    for _, other in pool.iterrows():
        oid = str(other.get("id"))
        if oid in exclude_ids:
            continue
        s = _similarity_score(anchor, other)
        if s == float("-inf"):
            continue
        scored.append((s, other))
    scored.sort(key=lambda x: -x[0])
    if not scored:
        return pool.iloc[0:0].copy()
    return pd.DataFrame([r[1] for r in scored[:k]]).reset_index(drop=True)


def _attach_cover_column(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    urls = [_resolve_cover_url(r) for _, r in out.iterrows()]
    out["__cover_resolved__"] = urls
    return out


def _row_matches_title_query(row: pd.Series, q: str) -> bool:
    if not q:
        return True
    ql = q.lower().strip()
    title = str(row.get("title", "") or "").lower()
    alt = str(row.get("alt_title", "") or "").lower()
    return ql in title or ql in alt


st.set_page_config(
    page_title="애니메이션·영화·드라마 추천",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp { background: linear-gradient(180deg, #e3f2fd 0%, #f5f9ff 45%, #eef6ff 100%); }
      [data-testid="stSidebar"] { background-color: rgba(225, 245, 254, 0.65); }
      /* 사이드바 등: 열 안 일반 버튼 */
      div[data-testid="column"] button { padding-top: 0.2rem; padding-bottom: 0.2rem; min-height: 2.1rem; font-size: 0.82rem; }

      /* 본문 해시태그: 가로 나열 · 글자 수만큼 너비(플랫폼 칩 안 secondary 버튼은 아래에서 덮어씀) */
      section.main [data-testid="baseButton-secondary"] {
        width: fit-content !important;
        max-width: 100% !important;
        display: inline-flex !important;
        justify-content: flex-start !important;
        text-align: left !important;
        white-space: nowrap !important;
        margin-left: 0 !important;
        border-radius: 999px !important;
        padding: 0.28rem 0.95rem !important;
        margin-bottom: 0.35rem !important;
        background: linear-gradient(180deg, #f8fafc 0%, #f1f5f9 100%) !important;
        border: 1px solid #e2e8f0 !important;
        color: #334155 !important;
        font-weight: 500 !important;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05) !important;
      }
      section.main [data-testid="baseButton-secondary"]:hover {
        border-color: #c7d2fe !important;
        color: #4338ca !important;
      }

      /* 해시태그 행(st.container key=htagrow_*): 가로 줄을 왼쪽부터 붙임 */
      section.main div[class*="st-key-htagrow"] div[data-testid="stHorizontalBlock"] {
        justify-content: flex-start !important;
        align-items: flex-start !important;
        flex-wrap: wrap !important;
      }
      section.main div[class*="st-key-htagrow"] div[data-testid="column"] {
        display: flex !important;
        justify-content: flex-start !important;
        align-items: flex-start !important;
      }
      section.main div[class*="st-key-htagrow"] div[data-testid="column"] .stButton {
        width: fit-content !important;
        max-width: 100% !important;
      }

      /* 플랫폼 칩: 아이콘+명칭이 한 박스 안 한 줄 · 내용 너비에 맞춤(이 페이지에서 플랫폼만 border 사용) */
      div[data-testid="stVerticalBlockBorderWrapper"] > div {
        width: fit-content !important;
        max-width: 100% !important;
      }
      div[data-testid="stVerticalBlockBorderWrapper"] {
        width: fit-content !important;
        max-width: 100% !important;
        display: inline-block !important;
        vertical-align: middle !important;
        border-radius: 12px !important;
        border: 1px solid rgba(148, 163, 184, 0.45) !important;
        background: linear-gradient(155deg, #ffffff 0%, #f8fafc 40%, #eef2ff 100%) !important;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06), 0 1px 0 rgba(255,255,255,0.85) inset !important;
        padding: 0.32rem 0.5rem !important;
        margin-bottom: 0.35rem !important;
        margin-right: 0.35rem !important;
      }
      div[data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: rgba(99, 102, 241, 0.55) !important;
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.12) !important;
      }
      /* 칩 내부 열·버튼이 칩 너비만 쓰도록 */
      div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="column"] {
        flex: 0 0 auto !important;
        width: auto !important;
        min-width: 0 !important;
      }
      div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="column"] button {
        width: auto !important;
        max-width: 100% !important;
        min-width: 0 !important;
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        color: #0f172a !important;
        font-weight: 600 !important;
        font-size: 0.86rem !important;
        letter-spacing: -0.01em !important;
        text-align: left !important;
        padding: 0.25rem 0.15rem 0.25rem 0 !important;
        min-height: auto !important;
        margin-bottom: 0 !important;
        border-radius: 0 !important;
        white-space: nowrap !important;
      }
      div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="column"] button:hover {
        color: #4338ca !important;
        border: none !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🎬 애니메이션·영화·드라마 추천")
st.caption(
    "나무위키 스타일 메타데이터를 바탕으로 추천합니다. 요약은 결말 스포일러를 피한 프리미스 중심이며, 성인 콘텐츠는 제외합니다. "
    "표지는 애니메이션은 Jikan, 영화·드라마는 Wikipedia 썸네일 API로 조회하며 `anime_poster_cache.json`에 캐시됩니다."
)

catalog = _load_catalog()
catalog = catalog[~catalog["adult"].astype(bool)].copy()

if "content_type" not in catalog.columns:
    catalog["content_type"] = "애니메이션"
catalog["content_type"] = catalog["content_type"].fillna("애니메이션").astype(str)

if "year" not in catalog.columns:
    catalog["year"] = pd.NA
catalog["year"] = pd.to_numeric(catalog["year"], errors="coerce")

if "has_live_action" not in catalog.columns:
    catalog["has_live_action"] = False
catalog["has_live_action"] = catalog["has_live_action"].fillna(False).astype(bool)


def _norm_cast_list(x: Any) -> list[str]:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return []
    if isinstance(x, list):
        return [str(i).strip() for i in x if i is not None and str(i).strip()]
    return []


if "cast" not in catalog.columns:
    catalog["cast"] = None
catalog["cast"] = catalog["cast"].apply(_norm_cast_list)

if "related_ids" not in catalog.columns:
    catalog["related_ids"] = None
catalog["related_ids"] = catalog["related_ids"].apply(_norm_related_list)

if "series_key" not in catalog.columns:
    catalog["series_key"] = ""
catalog["series_key"] = catalog["series_key"].fillna("").astype(str)

if "ip_key" not in catalog.columns:
    catalog["ip_key"] = ""
catalog["ip_key"] = catalog["ip_key"].fillna("").astype(str)

if "rt_tomatometer" not in catalog.columns:
    catalog["rt_tomatometer"] = pd.NA
catalog["rt_tomatometer"] = pd.to_numeric(catalog["rt_tomatometer"], errors="coerce")

if "rt_audience" not in catalog.columns:
    catalog["rt_audience"] = pd.NA
catalog["rt_audience"] = pd.to_numeric(catalog["rt_audience"], errors="coerce")

# country / genre options
all_countries = sorted({str(c) for c in catalog["country"].tolist() if pd.notna(c) and str(c).strip()})
all_genres = sorted(
    {g for genres in catalog["genres"].tolist() for g in (genres or []) if isinstance(g, str) and g.strip()}
)
all_age_groups = sorted({str(a) for a in catalog["age_group"].tolist() if pd.notna(a)})
_ht_set: set[str] = set()
for tags in catalog["hashtags"].tolist():
    for h in tags or []:
        if isinstance(h, str) and h.strip():
            _ht_set.add(h.strip())
for _, row in catalog.iterrows():
    for h in _cast_as_hashtag_strings(row):
        _ht_set.add(h)
all_hashtags = sorted(_ht_set)

all_platforms = sorted(
    {
        p
        for plats in catalog["platforms"].tolist()
        for p in (plats or [])
        if isinstance(p, str) and p.strip()
    }
)

_years = catalog["year"].dropna()
_year_min = int(_years.min()) if len(_years) else 1990
_year_max = int(_years.max()) if len(_years) else 2030

# 세션: 해시태그/플랫폼 위젯과 클릭 필터 연동
if "hashtag_query" not in st.session_state:
    st.session_state.hashtag_query = ""
if "hashtag_pick" not in st.session_state:
    st.session_state.hashtag_pick = []
if "platform_ms" not in st.session_state:
    st.session_state.platform_ms = list(all_platforms)
if "content_type_ms" not in st.session_state:
    st.session_state.content_type_ms = list(CONTENT_TYPES)
if "title_search" not in st.session_state:
    st.session_state.title_search = ""

with st.container():
    st.subheader("필터")
    st.multiselect(
        "콘텐츠 유형",
        options=CONTENT_TYPES,
        key="content_type_ms",
        help="애니메이션 / 영화 / 드라마 중 고릅니다. 비우면 전체로 간주합니다.",
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        selected_countries = st.multiselect(
            "제작국가",
            options=all_countries,
            default=all_countries,
            help="아무 것도 선택하지 않으면 전체로 간주합니다.",
        )
    with c2:
        selected_genres = st.multiselect(
            "장르",
            options=all_genres,
            default=[],
            help="선택한 장르와 겹치는 작품을 우선 추천합니다. 비워두면 장르 가중치 없이 추천합니다.",
        )
    with c3:
        age_group = st.selectbox("연령", options=["상관없음"] + all_age_groups, index=0)
    with c4:
        year_range = st.slider(
            "제작년도(방영·개봉·시리즈 시작 기준)",
            min_value=_year_min,
            max_value=_year_max,
            value=(_year_min, _year_max),
            help="카탈로그에 기록된 연도 범위 안에서만 추천합니다.",
        )

    r2a, r2b = st.columns(2)
    with r2a:
        original_mode = st.selectbox(
            "원작 유무",
            options=["상관없음", "원작 있음", "원작 없음"],
            index=0,
            help="만화·라이트노벨·게임 등 원작이 있는지 여부입니다.",
        )
    with r2b:
        live_action_mode = st.selectbox(
            "실사 영화·드라마 등",
            options=["상관없음", "실사 있음", "실사 없음"],
            index=0,
            help="해당 IP의 실사 영화·드라마 등 실사화가 카탈로그에 ‘있음’으로 표시된 작품만 걸러냅니다.",
        )

    st.markdown("**Rotten Tomatoes**")
    rt_range = st.slider(
        "토마토미터(비평) % 구간",
        min_value=0,
        max_value=100,
        value=(0, 100),
        key="rt_range",
        help="Rotten Tomatoes 토마토미터(비평가 합의) 기준입니다. 구간을 좁히면 해당 범위만 표시합니다. 0~100 전체이면 평점이 없는 항목도 포함합니다.",
    )

    st.markdown("**시청 플랫폼**")
    if all_platforms:
        st.multiselect(
            "시청 플랫폼(넷플릭스, 디즈니+ 등)",
            options=all_platforms,
            key="platform_ms",
            help="비워 두면 전체로 간주합니다. 카드/빠른 선택에서 플랫폼을 누르면 여기 선택값이 함께 바뀝니다.",
        )
    else:
        st.caption("카탈로그에 플랫폼 정보가 없습니다.")

    st.markdown("**제목 검색**")
    st.text_input(
        "제목(한글·영문 일부)",
        placeholder="예: 주술, Jujutsu, 오징어",
        key="title_search",
        help="검색어가 제목 또는 영문 부제에 포함된 작품을 아래에 표시하고, 이어서 비슷한 콘텐츠를 추천합니다.",
    )

    c_reset, _ = st.columns([0.22, 0.78])
    with c_reset:
        if st.button("해시태그·플랫폼·유형 필터 초기화", type="secondary"):
            st.session_state.hashtag_query = ""
            st.session_state.hashtag_pick = []
            st.session_state.platform_ms = list(all_platforms)
            st.session_state.content_type_ms = list(CONTENT_TYPES)
            st.session_state.title_search = ""
            st.session_state.rt_range = (0, 100)
            st.rerun()

    st.markdown("**해시태그 검색**")
    h1, h2 = st.columns([0.62, 0.38])
    with h1:
        st.text_input(
            "검색어(공백으로 여러 개, # 생략 가능)",
            placeholder="예: #성장 배구 또는 #스포츠",
            key="hashtag_query",
        )
    with h2:
        st.multiselect("해시태그 빠른 선택", options=all_hashtags, key="hashtag_pick")

    if all_platforms:
        st.caption("플랫폼 빠른 선택 · 아이콘과 이름이 한 칩 안에 묶여 있습니다")
        n = min(8, len(all_platforms))
        plat_slice = all_platforms[:n]
        qcols = st.columns(_platform_row_column_weights(plat_slice))
        for i, plat in enumerate(plat_slice):
            with qcols[i]:
                _platform_chip_clickable(
                    plat,
                    key=f"quick_pf_{i}",
                    help_text="이 플랫폼만 보도록 필터",
                )

st.divider()

rt_lo, rt_hi = int(rt_range[0]), int(rt_range[1])

selected_genres_set = set(selected_genres)

# country filter: empty multiselect => no filter
allowed_countries: set[str] | None
if not selected_countries:
    allowed_countries = None
else:
    allowed_countries = set(selected_countries)

selected_platforms = list(st.session_state.get("platform_ms", []) or [])
if not selected_platforms:
    allowed_platforms: set[str] | None = None
else:
    allowed_platforms = set(selected_platforms)

selected_content_types = list(st.session_state.get("content_type_ms", []) or [])
if not selected_content_types:
    allowed_content_types: set[str] | None = None
else:
    allowed_content_types = set(selected_content_types)

# hashtag tokens (세션 키와 동기)
hashtag_query = str(st.session_state.get("hashtag_query", "") or "")
hashtag_pick = list(st.session_state.get("hashtag_pick", []) or [])

tokens = _normalize_hashtag_tokens(hashtag_query)
for hp in hashtag_pick:
    if isinstance(hp, str) and hp.strip():
        t = hp.strip()
        if t.startswith("#"):
            t = t[1:]
        tokens.append(t.lower())
# de-dupe preserving order
seen: set[str] = set()
uniq_tokens: list[str] = []
for t in tokens:
    if t and t not in seen:
        seen.add(t)
        uniq_tokens.append(t)

filtered = []
for _, row in catalog.iterrows():
    ct = str(row.get("content_type") or "애니메이션").strip()
    if allowed_content_types is not None and ct not in allowed_content_types:
        continue
    if not _row_matches_hashtag_query(row, uniq_tokens):
        continue
    if not _row_matches_platforms(row, allowed_platforms):
        continue
    filtered.append(row)

catalog_f = pd.DataFrame(filtered) if filtered else catalog.iloc[0:0].copy()
if catalog_f.empty:
    st.warning("해시태그·플랫폼·검색 조건에 맞는 작품이 없습니다.")
    st.stop()

# 제작년도(범위) — 값 없는 행은 범위 밖으로 보지 않도록 제외
catalog_f = catalog_f[catalog_f["year"].notna()].copy()
if catalog_f.empty:
    st.warning("제작년도 정보가 있는 작품이 없습니다. 카탈로그를 확인해 주세요.")
    st.stop()

y_lo, y_hi = int(year_range[0]), int(year_range[1])
catalog_f = catalog_f[(catalog_f["year"] >= y_lo) & (catalog_f["year"] <= y_hi)].copy()
if catalog_f.empty:
    st.warning("선택한 제작년도 범위에 해당하는 작품이 없습니다.")
    st.stop()

if not (rt_lo == 0 and rt_hi == 100):
    catalog_f = catalog_f[catalog_f["rt_tomatometer"].notna()].copy()
    catalog_f = catalog_f[
        (catalog_f["rt_tomatometer"] >= float(rt_lo)) & (catalog_f["rt_tomatometer"] <= float(rt_hi))
    ].copy()
    if catalog_f.empty:
        st.warning(
            f"선택한 Rotten Tomatoes 토마토미터 구간({rt_lo}%~{rt_hi}%)에 해당하는 작품이 없습니다."
        )
        st.stop()

if live_action_mode == "실사 있음":
    catalog_f = catalog_f[catalog_f["has_live_action"].astype(bool)].copy()
elif live_action_mode == "실사 없음":
    catalog_f = catalog_f[~catalog_f["has_live_action"].astype(bool)].copy()

if catalog_f.empty:
    st.warning("선택한 실사(영화·드라마 등) 조건에 맞는 작품이 없습니다. 필터를 완화해 주세요.")
    st.stop()

scores = []
for _, row in catalog_f.iterrows():
    s = _score_one(
        row,
        selected_genres=selected_genres_set,
        age_group=age_group,
        original_mode=original_mode,
        allowed_countries=allowed_countries,
    )
    scores.append(s)

catalog_scored = catalog_f.copy()
catalog_scored["score"] = scores
catalog_scored = catalog_scored.sort_values("score", ascending=False)

recommendations = catalog_scored.head(RECOMMEND_N).copy()

st.subheader(f"추천 결과 (상위 {RECOMMEND_N}개)")
if recommendations.empty:
    st.warning("조건에 맞는 작품이 없습니다. 필터를 완화해 주세요.")
    st.stop()

with st.spinner(
    "웹에서 표지를 불러오는 중입니다(애니메이션: Jikan / 영화·드라마: Wikipedia). 첫 실행은 시간이 걸릴 수 있어요..."
):
    cover_urls: list[str] = []
    for _, r in recommendations.iterrows():
        cover_urls.append(_resolve_cover_url(r))
    recommendations = recommendations.reset_index(drop=True)
    recommendations["__cover_resolved__"] = cover_urls


def _render_card(row: pd.Series, *, key_suffix: str = "") -> None:
    title = str(row.get("title", ""))
    alt = str(row.get("alt_title", "") or "")
    country = str(row.get("country", "") or "")
    genres = row.get("genres") or []
    tags = _merged_display_tags(row)
    age_group_val = str(row.get("age_group", ""))
    length_val = str(row.get("length_category", ""))
    has_original = bool(row.get("has_original", False))
    original_type = str(row.get("original_type", "") or "")
    platforms = row.get("platforms") or []
    cover_url = str(row.get("__cover_resolved__", "") or row.get("cover_url", "") or "")
    summary = str(row.get("summary_no_spoiler", "") or "")

    col_l, col_r = st.columns([0.28, 0.72])
    with col_l:
        _cover_image(cover_url=cover_url, title=title)

    with col_r:
        st.markdown(
            f"### {title}" + (f" <span style='color:#64748b; font-size:14px;'>({alt})</span>" if alt else ""),
            unsafe_allow_html=True,
        )

        st.caption(f"유형: {str(row.get('content_type') or '애니메이션')}")
        rt_t = _safe_float(row.get("rt_tomatometer"))
        rt_a = _safe_float(row.get("rt_audience"))
        if rt_t is not None or rt_a is not None:
            parts: list[str] = []
            if rt_t is not None:
                parts.append(f"토마토미터(비평) {int(rt_t)}%")
            if rt_a is not None:
                parts.append(f"관객 스코어 {int(rt_a)}%")
            st.caption("Rotten Tomatoes · " + " · ".join(parts))
        if country:
            st.caption(f"제작국가: {country}")
        yv = row.get("year", None)
        if pd.notna(yv):
            try:
                st.caption(f"제작년도(방영·개봉·시리즈 기준): {int(yv)}")
            except Exception:
                st.caption(f"제작년도: {yv}")
        if genres:
            st.caption("장르: " + ", ".join(genres))
        st.caption(f"연령: {age_group_val}")
        st.caption(f"길이: {length_val} (추정: {row.get('episodes_est', '')}화)")
        st.caption(f"원작: {'있음' if has_original else '없음'}" + (f" · {original_type}" if original_type else ""))
        la = bool(row.get("has_live_action", False))
        st.caption(
            "실사(영화·드라마 등): "
            + ("있음(카탈로그 기준)" if la else "없음(카탈로그 기준)")
        )

        ctype = str(row.get("content_type") or "")
        cast_list = row.get("cast") if isinstance(row.get("cast"), list) else []
        if ctype in ("영화", "드라마") and cast_list:
            st.caption("출연: " + ", ".join(str(c) for c in cast_list if str(c).strip()))

        st.markdown("**해시태그** (클릭 시 검색 필터)")
        _hashtag_badges_clickable(tags, row_id=str(row.get("id", "x")), key_suffix=key_suffix)

        st.markdown("**스포 없는 간단 요약** (4~5줄)")
        _summary_clamped_block(summary, max_lines=5)

        st.markdown("**시청 플랫폼** (클릭 시 플랫폼 필터)")
        _platform_badges_clickable(
            platforms if isinstance(platforms, list) else [],
            row_id=str(row.get("id", "x")),
            key_suffix=key_suffix,
        )

        st.divider()


for _, r in recommendations.iterrows():
    _render_card(r, key_suffix="")

# --- 제목 검색 + 비슷한 콘텐츠 (필터와 별도로 전체 카탈로그 기준) ---
title_search_q = str(st.session_state.get("title_search", "") or "").strip()
if title_search_q:
    st.divider()
    st.subheader("제목 검색 결과")
    hits: list[pd.Series] = []
    for _, row in catalog.iterrows():
        if not _row_in_rt_range(row, rt_lo, rt_hi):
            continue
        if _row_matches_title_query(row, title_search_q):
            hits.append(row)
    if not hits:
        st.info("제목(한글/영문)에 검색어가 포함된 작품이 없습니다.")
    else:
        hits = hits[:8]
        hit_df = pd.DataFrame(hits).reset_index(drop=True)
        hit_df = _attach_cover_column(hit_df)
        exclude_for_similar: set[str] = {str(r.get("id")) for r in hits}
        for _, r in hit_df.iterrows():
            _render_card(r, key_suffix="_ts")

        anchor = hit_df.iloc[0]
        st.subheader("비슷한 콘텐츠")
        st.caption(
            "같은 시리즈(`series_key`), 같은 IP(`ip_key`), 연결 작품(`related_ids`), 장르·연도·해시태그·출연 겹침 등 "
            "카탈로그 메타데이터로 유사 작품을 골랐습니다. 실사화·다른 매체는 `ip_key`·`related_ids`로 연결할 수 있습니다."
        )
        similar_df = _find_similar_rows(anchor, catalog, exclude_ids=exclude_for_similar, k=8)
        if similar_df.empty:
            st.caption("연결된 유사 작품이 없거나 점수가 충분하지 않습니다. 카탈로그에 `series_key`/`ip_key`/`related_ids`를 보강해 보세요.")
        else:
            similar_df = _attach_cover_column(similar_df)
            for _, r in similar_df.iterrows():
                _render_card(r, key_suffix="_sim")
