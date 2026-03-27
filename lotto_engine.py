"""
한국 로또 6/45 당첨 데이터 로드 및 빈도 기반 추천(역대 미등장 조합).

데이터 출처(순서):
1) 공개 CSV(역대 1~N회)
2) 동행복권 JSON API(가능한 경우 N+1회부터 연속)
3) data/lotto_supplement.json (API·CSV보다 늦은 회차 보정)
"""
from __future__ import annotations

import csv
import io
import json
import math
import random
import re
from datetime import date as Date
from collections import Counter
from pathlib import Path
from typing import Iterable

import requests

GITHUB_LOTTO_API = "https://api.github.com/repos/godmode2k/lotto645/contents"
DH_LOTTERY_JSON = "https://www.dhlottery.co.kr/common.do?method=getLottoNumber&drwNo={}"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
)


def _http_timeout():
    """(연결, 읽기) — 동행복권·GitHub가 느리거나 막혀도 전체 앱이 장시간 멈추지 않게."""
    return (6, 14)


def _find_lotto_csv_download_url() -> str:
    r = requests.get(GITHUB_LOTTO_API, headers={"User-Agent": USER_AGENT}, timeout=_http_timeout())
    r.raise_for_status()
    for f in r.json():
        name = f.get("name", "")
        if name.endswith(".csv") and "lotto645" in name.lower():
            return f["download_url"]
    raise FileNotFoundError("lotto645 CSV not found in godmode2k/lotto645")


def _parse_int_field(s: str) -> int:
    """'10 명', '0 명' 등에서 정수만 추출."""
    m = re.search(r"(\d+)", s.replace(",", ""))
    return int(m.group(1)) if m else 0


def _parse_won_field(s: str) -> int:
    """'3,226,386,263 원', '0 원' 등에서 원 단위 정수 추출."""
    digits = re.sub(r"\D", "", s)
    return int(digits) if digits else 0


def after_tax_lotto_prize_krw(pre_tax: int) -> int:
    """
    복권 당첨금 실수령(추정).
    3억 원 이하: 소득세 20% + 주민세 2% = 22%
    3억 원 초과: 소득세 30% + 주민세 3% = 33%
    """
    if pre_tax <= 0:
        return 0
    if pre_tax <= 300_000_000:
        return int(pre_tax * (1 - 0.22))
    return int(pre_tax * (1 - 0.33))


def _supplement_path() -> Path:
    return Path(__file__).resolve().parent / "data" / "lotto_supplement.json"


def _fetch_dhlottery_json(drw_no: int) -> dict | None:
    """동행복권 getLottoNumber JSON. 차단·HTML 응답 시 None."""
    url = DH_LOTTERY_JSON.format(int(drw_no))
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/json, text/javascript, */*; q=0.01",
        "Referer": "https://www.dhlottery.co.kr/gameResult.do?method=byWin",
        "X-Requested-With": "XMLHttpRequest",
    }
    r = requests.get(url, headers=headers, timeout=_http_timeout())
    t = r.text.strip()
    if not t.startswith("{"):
        return None
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        return None


def _draw_from_dhlottery_api(j: dict) -> dict | None:
    if not j or j.get("returnValue") != "success":
        return None
    nums = sorted(int(j[f"drwtNo{i}"]) for i in range(1, 7))
    return {
        "draw": int(j["drwNo"]),
        "numbers": nums,
        "bonus": int(j["bnusNo"]),
        "first_prize_winners": int(j.get("firstPrzwnerCo") or 0),
        "first_prize_pre_tax_krw": int(j.get("firstWinamnt") or 0),
        "draw_date": j.get("drwNoDate"),
    }


def _normalize_draw(d: dict) -> dict:
    out = {
        "draw": int(d["draw"]),
        "numbers": sorted(int(x) for x in d["numbers"]),
        "bonus": int(d["bonus"]),
    }
    if "first_prize_winners" in d:
        out["first_prize_winners"] = int(d["first_prize_winners"])
    if "first_prize_pre_tax_krw" in d:
        out["first_prize_pre_tax_krw"] = int(d["first_prize_pre_tax_krw"])
    if "draw_date" in d and d["draw_date"]:
        out["draw_date"] = str(d["draw_date"])
    return out


def _load_supplement_draws() -> list[dict]:
    p = _supplement_path()
    if not p.is_file():
        return []
    with open(p, encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, list):
        return []
    return [_normalize_draw(x) for x in raw]


def draw_sequence_has_gaps(draws: list[dict]) -> bool:
    """회차 번호가 1씩 이어지지 않으면 True."""
    if len(draws) < 2:
        return False
    for i in range(1, len(draws)):
        if draws[i]["draw"] != draws[i - 1]["draw"] + 1:
            return True
    return False


# 회차 빈 구간 보정: **정확히 1회차만 비었을 때만** API 1회(대규모 구간은 스킵 → 로딩 시간 폭주 방지)
_GAP_FILL_MAX_API_CALLS = 40


def _fill_gaps_with_dhlottery_api(by_draw: dict[int, dict]) -> None:
    """정렬된 회차 목록에서 **바로 이웃이 아니지만 딱 1개만 빠진** 경우만 API로 채운다."""
    ordered = sorted(by_draw.values(), key=lambda x: x["draw"])
    api_calls = 0
    for i in range(1, len(ordered)):
        prev_no, cur_no = ordered[i - 1]["draw"], ordered[i]["draw"]
        if cur_no - prev_no != 2:
            continue
        drw = prev_no + 1
        if drw in by_draw:
            continue
        if api_calls >= _GAP_FILL_MAX_API_CALLS:
            return
        api_calls += 1
        j = _fetch_dhlottery_json(drw)
        parsed = _draw_from_dhlottery_api(j) if j else None
        if parsed:
            by_draw[drw] = parsed


def _parse_draw_row(row: list[str]) -> dict | None:
    if not row or row[0] == "No":
        return None
    draw_raw = row[1].replace(",", "").strip()
    nums = [int(row[i]) for i in range(2, 8)]
    bonus = int(row[8])
    out: dict = {
        "draw": int(draw_raw),
        "numbers": sorted(nums),
        "bonus": bonus,
    }
    if len(row) >= 12:
        out["first_prize_winners"] = _parse_int_field(row[10])
        out["first_prize_pre_tax_krw"] = _parse_won_field(row[11])
    return out


def _load_csv_draws() -> list[dict]:
    url = _find_lotto_csv_download_url()
    r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=(8, 45))
    r.raise_for_status()
    text = r.content.decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(text)))
    out: list[dict] = []
    for row in rows:
        d = _parse_draw_row(row)
        if d:
            out.append(d)
    out.sort(key=lambda x: x["draw"])
    return out


def fetch_draws() -> list[dict]:
    """
    CSV + 동행복권 API(연속 신규 회차) + data/lotto_supplement.json 을 합친 회차 목록.
    """
    by_draw: dict[int, dict] = {}
    for d in _load_csv_draws():
        by_draw[d["draw"]] = d

    max_csv = max(by_draw.keys()) if by_draw else 0
    # 연속 신규 회차는 보통 소수만 있음 — 40회 연속 호출은 느린 네트워크에서 체감 지연이 큼
    _max_forward_new = 12
    for drw in range(max_csv + 1, max_csv + 1 + _max_forward_new):
        j = _fetch_dhlottery_json(drw)
        parsed = _draw_from_dhlottery_api(j) if j else None
        if parsed:
            by_draw[drw] = parsed
        else:
            break

    for d in _load_supplement_draws():
        by_draw[d["draw"]] = d

    _fill_gaps_with_dhlottery_api(by_draw)

    return sorted(by_draw.values(), key=lambda x: x["draw"])


def build_frequency(draws: Iterable[dict]) -> Counter[int]:
    """당첨번호 6개만 집계(보너스 제외)."""
    c: Counter[int] = Counter()
    for d in draws:
        for n in d["numbers"]:
            c[n] += 1
    return c


def build_historical_combinations(draws: Iterable[dict]) -> set[frozenset[int]]:
    return {frozenset(d["numbers"]) for d in draws}


def weighted_combo(
    freq: Counter[int],
    rng: random.Random,
    *,
    min_weight: float = 1.0,
) -> list[int]:
    """출현 빈도에 비례한 가중으로 6개를 비복원 추출한다."""
    pool = list(range(1, 46))
    chosen: list[int] = []
    for _ in range(6):
        weights = [freq.get(n, 0) + min_weight for n in pool]
        pick = rng.choices(pool, weights=weights, k=1)[0]
        chosen.append(pick)
        pool.remove(pick)
    return sorted(chosen)


def recommend_never_drawn(
    draws: list[dict],
    *,
    count: int = 5,
    max_attempts: int = 50_000,
    seed: int | None = None,
) -> tuple[list[list[int]], Counter[int], dict]:
    """
    빈도가 높은 번호에 가중을 두되, 역대 6개 조합에 나온 적 없는 조합을 추천한다.
    """
    freq = build_frequency(draws)
    hist = build_historical_combinations(draws)
    rng = random.Random(seed)
    seen: set[frozenset[int]] = set()
    picks: list[list[int]] = []
    attempts = 0
    while len(picks) < count and attempts < max_attempts:
        attempts += 1
        combo = weighted_combo(freq, rng)
        key = frozenset(combo)
        if key in hist or key in seen:
            continue
        seen.add(key)
        picks.append(combo)
    meta = {
        "attempts": attempts,
        "total_draws": len(draws),
        "historical_unique_combos": len(hist),
    }
    return picks, freq, meta


def combo_log_score(
    freq: Counter[int],
    combo: list[int],
    *,
    min_weight: float = 1.0,
) -> float:
    """빈도 가중치로 조합 '점수'(로그 누적) 계산."""
    # prob ~= product(weight(n)) 이라 가정하고, product는 언더플로 방지를 위해 log로 누적.
    return sum(math.log(freq.get(n, 0) + min_weight) for n in combo)


def best_never_drawn_combo(
    draws: list[dict],
    *,
    max_attempts: int = 50_000,
    seed: int | None = None,
    min_weight: float = 1.0,
) -> tuple[list[int] | None, dict]:
    """
    역대 당첨 6개 조합과 한 번도 일치하지 않는 조합들 중,
    빈도 가중치 기준으로 점수가 가장 높은 조합 1개를 탐색한다.
    """
    freq = build_frequency(draws)
    hist = build_historical_combinations(draws)
    rng = random.Random(seed)

    best_combo: list[int] | None = None
    best_score = float("-inf")

    seen: set[frozenset[int]] = set()
    attempts = 0
    while attempts < max_attempts:
        attempts += 1
        combo = weighted_combo(freq, rng, min_weight=min_weight)
        key = frozenset(combo)
        if key in hist or key in seen:
            continue
        seen.add(key)

        score = combo_log_score(freq, combo, min_weight=min_weight)
        if score > best_score:
            best_combo = combo
            best_score = score

    meta = {
        "attempts": attempts,
        "historical_unique_combos": len(hist),
        "found_never_drawn_candidates": len(seen),
        "best_score": best_score,
    }
    return best_combo, meta


def freq_table(freq: Counter[int]) -> list[tuple[int, int]]:
    return sorted(((n, freq.get(n, 0)) for n in range(1, 46)), key=lambda x: (-x[1], x[0]))


def freq_top_percent(
    freq: Counter[int],
    *,
    draws_count: int,
    top_k: int = 10,
) -> list[tuple[int, float, int]]:
    """
    당첨 6개 기준 출현 비율(%).
    비율 = 해당 번호 출현 횟수 / (전체 회차 × 6) × 100
    """
    total_slots = max(1, draws_count * 6)
    rows: list[tuple[int, float, int]] = []
    for n in range(1, 46):
        c = freq.get(n, 0)
        pct = 100.0 * c / total_slots
        rows.append((n, pct, c))
    rows.sort(key=lambda x: (-x[2], x[0]))
    return rows[:top_k]


def number_appearance_history(draws: list[dict], n: int) -> list[dict]:
    """특정 번호가 당첨 6개 또는 보너스로 나온 회차 목록(회차 오름차순)."""
    if n < 1 or n > 45:
        return []
    out: list[dict] = []
    for d in draws:
        if n in d["numbers"]:
            out.append(
                {
                    "draw": d["draw"],
                    "draw_date": d.get("draw_date"),
                    "구분": "당첨번호",
                }
            )
        elif d.get("bonus") == n:
            out.append(
                {
                    "draw": d["draw"],
                    "draw_date": d.get("draw_date"),
                    "구분": "보너스",
                }
            )
    return out


def combo_drawing_matches(draws: list[dict], combo: list[int]) -> list[dict]:
    """
    6개 번호 조합이 역대 **당첨 6개**와 동일한 회차 목록(회차 오름차순).
    순서는 무시하고 비교한다. 유효하지 않은 조합이면 빈 리스트.
    """
    if len(combo) != 6 or len(frozenset(combo)) != 6:
        return []
    if any(n < 1 or n > 45 for n in combo):
        return []
    target = frozenset(combo)
    out: list[dict] = []
    for d in draws:
        if frozenset(d["numbers"]) == target:
            out.append(
                {
                    "draw": d["draw"],
                    "draw_date": d.get("draw_date"),
                    "first_prize_pre_tax_krw": d.get("first_prize_pre_tax_krw"),
                    "first_prize_winners": d.get("first_prize_winners"),
                }
            )
    return out


def extract_combo_from_birthdate(birth: Date) -> list[int]:
    """
    생년월일(YYYYMMDD)에서 숫자를 추출해 1~45 사이 서로 다른 6개 조합을 만든다.
    - 날짜 문자열의 인접 2자리(pair)를 만들어 (pair % 45)+1 형태로 변환
    - 중복이 나오면 같은 방식으로 추가 생성(그래도 부족하면 결정적 RNG로 보정)
    """
    s = birth.strftime("%Y%m%d")
    digits = [int(ch) for ch in s]
    if len(digits) != 8:
        return []

    nums: list[int] = []
    i = 0
    while len(nums) < 6 and i < 200:
        a = digits[i % len(digits)]
        b = digits[(i + 1) % len(digits)]
        pair = a * 10 + b
        cand = (pair % 45) + 1
        if cand not in nums:
            nums.append(cand)
        i += 1

    if len(nums) < 6:
        import hashlib

        seed = int(hashlib.sha256(s.encode("utf-8")).hexdigest(), 16) % (2**31 - 1)
        rng = random.Random(seed)
        while len(nums) < 6:
            cand = rng.randint(1, 45)
            if cand not in nums:
                nums.append(cand)

    if len(nums) != 6:
        return sorted(nums)[:6]
    return sorted(nums)
