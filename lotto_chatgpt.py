"""
OpenAI Chat Completions로 사용자 메시지 기반 로또 6/45 번호 6개 제안.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from typing import Any

_SYSTEM_PROMPT = """당신은 한국 로또 6/45(1~45 중 서로 다른 숫자 6개)를 위한 도우미입니다.
사용자의 메시지(기분, 소원, 행운, 기념일, 좋아하는 숫자 등)를 반영해 **서로 다른 정수 6개**를 골라 주세요.

반드시 아래 JSON 한 객체만 출력하세요. 다른 설명·마크다운·코드펜스는 넣지 마세요.
{"numbers":[정수6개,1~45],"comment":"한국어로 한두 문장, 왜 이 숫자를 골랐는지"}

규칙:
- numbers는 길이 6, 모두 1 이상 45 이하, 서로 다름.
- 무작위 추첨을 보장할 수 없음을 알고 있으며, 재미·응원 목적임을 전제로 합니다.
"""


def _parse_numbers_from_json(text: str) -> tuple[list[int] | None, str]:
    text = text.strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{[\s\S]*\}", text)
        if not m:
            return None, ""
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None, ""
    nums = data.get("numbers")
    comment = str(data.get("comment", "") or "").strip()
    if not isinstance(nums, list):
        return None, comment
    cleaned: list[int] = []
    for x in nums:
        if isinstance(x, bool):
            continue
        if isinstance(x, int) and 1 <= x <= 45:
            cleaned.append(x)
        elif isinstance(x, float) and abs(x - round(x)) < 1e-9:
            v = int(round(x))
            if 1 <= v <= 45:
                cleaned.append(v)
    seen: set[int] = set()
    out: list[int] = []
    for n in cleaned:
        if n not in seen:
            seen.add(n)
            out.append(n)
        if len(out) == 6:
            break
    if len(out) != 6:
        return None, comment
    return sorted(out), comment


def _fallback_numbers_from_text(seed_text: str) -> list[int]:
    h = int(hashlib.sha256(seed_text.encode("utf-8")).hexdigest(), 16)
    rng = random.Random(h % (2**32 - 1))
    pool = list(range(1, 46))
    rng.shuffle(pool)
    return sorted(pool[:6])


def gpt_recommend_lotto_numbers(
    api_key: str,
    *,
    user_message: str,
    prior_turns: list[dict[str, str]],
) -> tuple[list[int], str, str | None]:
    """
    prior_turns: {"role":"user"|"assistant","content": str}
    반환: (numbers 6개, assistant_comment, error_or_None)
    """
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    messages: list[dict[str, str]] = [{"role": "system", "content": _SYSTEM_PROMPT}]
    for t in prior_turns[-12:]:
        r, c = t.get("role"), t.get("content")
        if r in ("user", "assistant") and isinstance(c, str) and c.strip():
            messages.append({"role": r, "content": c.strip()})
    messages.append({"role": "user", "content": user_message.strip()})

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0.75,
        )
        raw = (resp.choices[0].message.content or "").strip()
    except Exception as e:
        nums = _fallback_numbers_from_text(user_message + repr(prior_turns))
        return (
            nums,
            "API 호출에 실패해 같은 입력을 바탕으로 **임의 조합**을 만들었습니다. "
            f"({e!s})",
            str(e),
        )

    nums, comment = _parse_numbers_from_json(raw)
    if nums is None:
        nums = _fallback_numbers_from_text(user_message + raw)
        comment = (comment + " " if comment else "") + "(형식 오류로 **대체 조합**을 사용했습니다.)"
    return nums, (comment.strip() or "추천 번호입니다."), None
