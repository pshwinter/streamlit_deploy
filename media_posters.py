"""
표지 URL 조회: 애니메이션은 Jikan, 영화·드라마는 Wikipedia 썸네일 API.
캐시 파일: anime_poster_cache.json (기존 경로 유지)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import requests

CACHE_PATH = Path(__file__).resolve().parent / "anime_poster_cache.json"
JIKAN_SEARCH = "https://api.jikan.moe/v4/anime"
WIKI_HEADERS = {"User-Agent": "StreamlitMediaRecommender/1.0 (educational; poster thumbnails)"}


def _load_cache() -> dict[str, str]:
    if not CACHE_PATH.exists():
        return {}
    try:
        raw = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in raw.items() if v}
    except Exception:
        return {}


def _save_cache(cache: dict[str, str]) -> None:
    CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def fetch_poster_from_web(anime_id: str, search_query: str, *, last_error: list[str] | None = None) -> str:
    """Jikan (애니메이션)."""
    anime_id = str(anime_id).strip()
    if not anime_id:
        return ""

    cache = _load_cache()
    if anime_id in cache and cache[anime_id].startswith("http"):
        return cache[anime_id]

    q = (search_query or "").strip()
    if not q:
        return ""

    params = {"q": q, "limit": 1, "sfw": "true"}

    for attempt in range(3):
        try:
            resp = requests.get(JIKAN_SEARCH, params=params, headers=WIKI_HEADERS, timeout=20)
            if resp.status_code == 429:
                time.sleep(1.2 * (attempt + 1))
                continue
            resp.raise_for_status()
            payload = resp.json()
            items = payload.get("data") or []
            if not items:
                break

            first = items[0]
            images = (first.get("images") or {}).get("jpg") or {}
            poster = images.get("large_image_url") or images.get("image_url") or ""
            poster = str(poster).strip()
            if poster.startswith("http"):
                cache[anime_id] = poster
                _save_cache(cache)
                time.sleep(0.35)
                return poster
            break
        except Exception as e:
            if last_error is not None:
                last_error.append(str(e))
            time.sleep(0.6 * (attempt + 1))

    time.sleep(0.35)
    return ""


def fetch_wikipedia_thumbnail(media_id: str, query_en: str, query_ko: str = "") -> str:
    """Wikipedia API로 검색 후 pageimages 썸네일 (영화·드라마 등)."""
    media_id = str(media_id).strip()
    if not media_id:
        return ""

    cache = _load_cache()
    if media_id in cache and cache[media_id].startswith("http"):
        return cache[media_id]

    pairs: list[tuple[str, str]] = []
    if (query_en or "").strip():
        pairs.append(("https://en.wikipedia.org/w/api.php", query_en.strip()))
    if (query_ko or "").strip() and query_ko.strip() != (query_en or "").strip():
        pairs.append(("https://ko.wikipedia.org/w/api.php", query_ko.strip()))
    if not pairs and (query_ko or "").strip():
        pairs.append(("https://ko.wikipedia.org/w/api.php", query_ko.strip()))

    for api, q in pairs:
        try:
            r = requests.get(
                api,
                params={"action": "query", "list": "search", "srsearch": q, "format": "json", "srlimit": 1},
                headers=WIKI_HEADERS,
                timeout=20,
            )
            r.raise_for_status()
            hits = r.json().get("query", {}).get("search") or []
            if not hits:
                continue
            title = hits[0].get("title") or ""
            if not title:
                continue

            r2 = requests.get(
                api,
                params={
                    "action": "query",
                    "titles": title,
                    "prop": "pageimages",
                    "format": "json",
                    "pithumbsize": 500,
                },
                headers=WIKI_HEADERS,
                timeout=20,
            )
            r2.raise_for_status()
            pages = r2.json().get("query", {}).get("pages") or {}
            for page in pages.values():
                th = (page.get("thumbnail") or {}).get("source")
                if th and str(th).startswith("http"):
                    cache[media_id] = str(th)
                    _save_cache(cache)
                    time.sleep(0.35)
                    return str(th)
        except Exception:
            continue
        time.sleep(0.25)

    time.sleep(0.35)
    return ""


def fetch_poster_unified(
    media_id: str,
    content_type: str,
    alt_title: str,
    title: str,
    *,
    last_error: list[str] | None = None,
) -> str:
    ct = (content_type or "애니메이션").strip()
    if ct == "애니메이션":
        return fetch_poster_from_web(media_id, alt_title or title, last_error=last_error)
    return fetch_wikipedia_thumbnail(media_id, (alt_title or "").strip(), (title or "").strip())


def get_cached_poster_only(media_id: str) -> str:
    cache = _load_cache()
    return str(cache.get(str(media_id), "") or "")
