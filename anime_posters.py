"""하위 호환: `media_posters`를 그대로 노출합니다."""

from media_posters import (  # noqa: F401
    fetch_poster_from_web,
    fetch_poster_unified,
    fetch_wikipedia_thumbnail,
    get_cached_poster_only,
)
