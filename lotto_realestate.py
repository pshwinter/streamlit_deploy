"""
서울 아파트 매매 실거래가 — 서울 열린데이터광장 Open API.
데이터셋: 서울시 부동산 실거래가 정보
https://data.seoul.go.kr/dataList/OA-21275/S/1/datasetView.do

- 인증키: 서울 열린데이터광장에서 발급한 Open API 키를
  환경 변수 SEOUL_OPEN_API_KEY 또는 Streamlit secrets SEOUL_OPEN_API_KEY 로 설정합니다.
- 키가 없거나 조회 실패 시 data/seoul_apt_median_prices.json 의 참고 중앙값을 씁니다.
- 실거래 집계: 계약일이 [_APT_WINDOW_START, _APT_WINDOW_END] 구간(기본 2025-12~2026-03)이며,
  그중 **가장 최근 거래가 있는 연·월**의 거래만으로 중앙값을 낸다.

API 서비스명: tbLnOpendataRtmsV (JSON)
엔드포인트: http://openapi.seoul.go.kr:8088/{인증키}/json/tbLnOpendataRtmsV/시작/끝/신고년도/자치구코드/자치구명
"""
from __future__ import annotations

import json
import os
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests

# 서울시 자치구코드(CGG_CD) — 열린데이터광장 부동산 실거래와 동일 5자리
_SEOUL_GU_CODE: dict[str, str] = {
    "종로구": "11110",
    "중구": "11140",
    "용산구": "11170",
    "성동구": "11200",
    "광진구": "11215",
    "동대문구": "11230",
    "중랑구": "11260",
    "성북구": "11290",
    "강북구": "11305",
    "도봉구": "11320",
    "노원구": "11350",
    "은평구": "11380",
    "서대문구": "11410",
    "마포구": "11440",
    "양천구": "11470",
    "강서구": "11500",
    "구로구": "11530",
    "금천구": "11545",
    "영등포구": "11560",
    "동작구": "11590",
    "관악구": "11620",
    "서초구": "11650",
    "강남구": "11680",
    "송파구": "11710",
    "강동구": "11740",
}

_SEOUL_OPENAPI_HOST = "http://openapi.seoul.go.kr:8088"
_SEOUL_RTMS_SERVICE = "tbLnOpendataRtmsV"

# 실거래 후보 구간(계약일 CTRT_DAY): 이 범위 안에서만 집계한 뒤, **최신 거래월**만 중앙값에 사용
_APT_WINDOW_START = date(2025, 12, 1)
_APT_WINDOW_END = date(2026, 3, 31)
# Open API 신고년도(RCPT_YR) 후보 — 구간이 연말~익년 초라 3개 연도를 본다
_APT_ACC_YEARS: tuple[int, ...] = (2027, 2026, 2025)


def get_apt_trade_ref_key() -> tuple[int, int, int, int]:
    """
    실거래 집계 구간(시작·끝 연·월).
    Streamlit `cache_data`에 넣으면 구간이 바뀔 때 캐시가 분리된다.
    """
    return (
        _APT_WINDOW_START.year,
        _APT_WINDOW_START.month,
        _APT_WINDOW_END.year,
        _APT_WINDOW_END.month,
    )


def _contract_date_in_apt_window(cd: date) -> bool:
    return _APT_WINDOW_START <= cd <= _APT_WINDOW_END


def _project_root() -> Path:
    return Path(__file__).resolve().parent


def _fallback_json_path() -> Path:
    return _project_root() / "data" / "seoul_apt_median_prices.json"


def _load_fallback_prices() -> dict[str, Any]:
    p = _fallback_json_path()
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _norm_name(s: str) -> str:
    return re.sub(r"\s+", "", s.strip())


def _apt_name_match(api_name: str | None, keyword: str) -> bool:
    if not api_name or not keyword:
        return False
    a = _norm_name(api_name)
    k = _norm_name(keyword)
    return k in a or a in k


def _row_txt(row: dict[str, Any], *keys: str) -> str:
    for k in keys:
        v = row.get(k)
        if v is None:
            continue
        s = str(v).strip()
        if s:
            return s
    return ""


def _is_cancelled(row: dict[str, Any]) -> bool:
    c = _row_txt(row, "RTRCN_DAY", "CNTL_YMD", "cntl_ymd")
    return bool(c and c not in ("null", "None"))


def _is_apartment_row(row: dict[str, Any]) -> bool:
    u = _row_txt(row, "BLDG_USG", "HOUSE_TYPE", "house_type")
    if not u:
        return False
    return "아파트" in u or _norm_name(u) == _norm_name("아파트")


def _thing_amt_manwon(row: dict[str, Any]) -> int | None:
    raw = _row_txt(row, "THING_AMT", "OBJ_AMT", "obj_amt")
    if not raw:
        return None
    s = raw.replace(",", "").strip()
    if not s.isdigit():
        return None
    return int(s)


def _arch_area_m2(row: dict[str, Any]) -> float | None:
    raw = _row_txt(row, "ARCH_AREA", "BLDG_AREA", "bldg_area")
    if not raw:
        return None
    try:
        return float(str(raw).replace(",", "."))
    except ValueError:
        return None


def _is_32pye_band_m2(m2: float) -> bool:
    return 83.0 <= m2 <= 112.0


def _contract_date_from_row(row: dict[str, Any]) -> date | None:
    """계약일(또는 신고 기준일) — CTRT_DAY·DEAL_YMD 등 YYYYMMDD."""
    raw = _row_txt(row, "CTRT_DAY", "DEAL_YMD", "deal_ymd")
    if not raw:
        return None
    s = raw.replace("-", "").replace(".", "").strip()
    if len(s) >= 8 and s[:8].isdigit():
        try:
            return datetime.strptime(s[:8], "%Y%m%d").date()
        except ValueError:
            return None
    return None


def _parse_seoul_rtms_json(content: str) -> tuple[dict[str, Any] | None, str | None]:
    text = (content or "").strip()
    if "ERROR-335" in text or "ERROR-336" in text:
        # sample 키 등: 한 번에 최대 5건만 허용 → 호출부에서 chunk 축소 후 재시도
        return None, "ERROR-335"
    try:
        data = json.loads(content)
    except json.JSONDecodeError as e:
        return None, str(e)
    block = data.get(_SEOUL_RTMS_SERVICE)
    if not isinstance(block, dict):
        return None, "응답 형식 오류"
    result = block.get("RESULT") or {}
    code = (result.get("CODE") or "").strip()
    msg = (result.get("MESSAGE") or "").strip()
    if code and code != "INFO-000":
        return None, f"{code}: {msg}"
    return block, None


def _rows_from_block(block: dict[str, Any]) -> list[dict[str, Any]]:
    rows = block.get("row")
    if rows is None:
        return []
    if isinstance(rows, dict):
        return [rows]
    if isinstance(rows, list):
        return [r for r in rows if isinstance(r, dict)]
    return []


def fetch_seoul_median_32pye_krw(
    gu: str,
    apt_keyword: str,
    *,
    api_key: str,
    max_pages_per_year: int = 40,
    timeout: float = 25.0,
) -> tuple[int | None, str]:
    """
    서울 열린데이터광장 부동산 실거래: 해당 구·단지(부분일치)·아파트·전용(건축)면적 32평대 근접 거래.
    계약일이 [_APT_WINDOW_START, _APT_WINDOW_END]인 후보를 모은 뒤,
    그중 **가장 최근 거래가 있는 연·월**의 거래만으로 물건금액(만원→원) 중앙값을 낸다.
    """
    if not api_key.strip():
        return None, ""
    sgg_cd = _SEOUL_GU_CODE.get(gu)
    if not sgg_cd:
        return None, f"자치구코드 없음({gu})"

    pairs: list[tuple[int, date]] = []
    headers = {"User-Agent": "Mozilla/5.0 (compatible; lotto-app/1.0)"}
    key_seg = quote(api_key.strip(), safe="")

    for acc_year in _APT_ACC_YEARS:
        start = 1
        pages = 0
        total_count: int | None = None
        chunk = 1000

        while pages < max_pages_per_year:
            end = start + chunk - 1
            path = (
                f"/{key_seg}/json/{_SEOUL_RTMS_SERVICE}/"
                f"{start}/{end}/{acc_year}/{sgg_cd}/{quote(gu)}"
            )
            url = f"{_SEOUL_OPENAPI_HOST}{path}"
            try:
                r = requests.get(url, headers=headers, timeout=timeout)
            except requests.RequestException:
                break
            if r.status_code != 200:
                break

            block, err = _parse_seoul_rtms_json(r.text)
            if err == "ERROR-335" and chunk > 5:
                chunk = 5
                continue
            if err == "ERROR-335" and chunk <= 5:
                break
            if err:
                if err != "ERROR-335" and ("제한" in err or "LIMIT" in err.upper()):
                    return None, err
                break
            if block is None:
                break

            if total_count is None:
                try:
                    total_count = int(block.get("list_total_count") or 0)
                except (TypeError, ValueError):
                    total_count = 0

            for row in _rows_from_block(block):
                row_gu = _row_txt(row, "CGG_NM", "SGG_NM")
                if row_gu and row_gu != gu:
                    continue
                if _is_cancelled(row):
                    continue
                if not _is_apartment_row(row):
                    continue
                nm = _row_txt(row, "BLDG_NM", "bldg_nm")
                if not _apt_name_match(nm, apt_keyword):
                    continue
                m2 = _arch_area_m2(row)
                if m2 is None or not _is_32pye_band_m2(m2):
                    continue
                cd = _contract_date_from_row(row)
                if cd is None or not _contract_date_in_apt_window(cd):
                    continue
                man = _thing_amt_manwon(row)
                if man and man > 0:
                    pairs.append((man * 10_000, cd))

            pages += 1
            if total_count is not None and end >= total_count:
                break
            start += chunk

    if not pairs:
        return None, (
            "서울 실거래 조회 결과 없음("
            f"{_APT_WINDOW_START.year}.{_APT_WINDOW_START.month}~{_APT_WINDOW_END.year}.{_APT_WINDOW_END.month} "
            "계약 구간·단지명·면적·아파트 필터)"
        )

    latest_ym = max((cd.year, cd.month) for _, cd in pairs)
    ly, lm = latest_ym
    prices = [p for p, cd in pairs if (cd.year, cd.month) == latest_ym]
    prices.sort()
    mid = prices[len(prices) // 2]
    ref = (
        f"서울 열린데이터광장·부동산 실거래가(tbLnOpendataRtmsV) · "
        f"후보 구간 {_APT_WINDOW_START.year}년 {_APT_WINDOW_START.month}월~{_APT_WINDOW_END.year}년 {_APT_WINDOW_END.month}월 계약 중 "
        f"최신 거래월 {ly}년 {lm}월 적용 · 아파트 · 32평대(전용㎡) 중앙값 · 건수 {len(prices)}"
    )
    return mid, ref


def _format_ref_month_korean(ref_month_raw: str) -> str:
    if not ref_month_raw or not isinstance(ref_month_raw, str):
        return ""
    s = ref_month_raw.strip()
    if not s:
        return ""
    m = re.match(r"^(\d{4})-(\d{1,2})~(\d{4})-(\d{1,2})$", s)
    if m:
        return (
            f"{int(m.group(1))}년 {int(m.group(2))}월~"
            f"{int(m.group(3))}년 {int(m.group(4))}월"
        )
    m = re.match(r"^(\d{4})-(\d{1,2})$", s)
    if m:
        return f"{int(m.group(1))}년 {int(m.group(2))}월"
    return s


def fallback_median_krw(gu: str, apt_name: str) -> tuple[int | None, str]:
    data = _load_fallback_prices()
    key = f"{gu}|{apt_name}"
    row = data.get(key)
    if not isinstance(row, dict):
        return None, ""
    v = row.get("median_krw")
    if not isinstance(v, int) or v <= 0:
        return None, ""
    ref_m = _format_ref_month_korean(str(row.get("ref_month", "") or ""))
    note = row.get("note", "참고 중앙값(JSON)")
    tail = f" · 기준월 {ref_m}" if ref_m else ""
    return v, f"{note}{tail}"


def resolve_apt_price_32pye_for_label(
    apt_label: str,
    *,
    service_key: str = "",
    known_pairs: list[tuple[str, str]] | None = None,
) -> tuple[int, str]:
    """
    '서울 송파구 헬리오시티' 형식 라벨 → (가격원, 설명문).
    service_key: 서울 열린데이터광장 Open API 인증키.
    """
    if not apt_label.startswith("서울 "):
        return 2_500_000_000, "추정(형식 오류)"
    rest = apt_label[3:].strip()
    gu, name = "", ""
    if known_pairs:
        for g, n in known_pairs:
            cand = f"서울 {g} {n}"
            if apt_label == cand:
                gu, name = g, n
                break
    if not gu:
        for g in _SEOUL_GU_CODE:
            if rest.startswith(g + " "):
                gu = g
                name = rest[len(g) + 1 :].strip()
                break
    if not gu or not name:
        return 2_500_000_000, "추정(구·단지 파싱 실패)"

    sk = service_key.strip() or os.environ.get("SEOUL_OPEN_API_KEY", "").strip()
    p, note = fetch_seoul_median_32pye_krw(gu, name, api_key=sk)
    if p:
        return p, note

    p2, n2 = fallback_median_krw(gu, name)
    if p2:
        return p2, n2

    return 2_500_000_000, "추정(실거래·JSON 모두 없음)"


def get_seoul_open_api_key_from_environ() -> str:
    return os.environ.get("SEOUL_OPEN_API_KEY", "").strip()
