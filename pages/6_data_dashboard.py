"""
데이터 대시보드 — CSV 기반 템플릿 (마크다운 기반 기획안 실행 코드)
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


st.set_page_config(
    page_title="데이터 대시보드",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .stApp { background: linear-gradient(180deg, #e3f2fd 0%, #f5f9ff 45%, #eef6ff 100%); }
        [data-testid="stSidebar"] { background-color: rgba(225, 245, 254, 0.65); }
    </style>
    """,
    unsafe_allow_html=True,
)


MetricMode = Literal["sum", "mean", "count", "ratio"]
TimeUnit = Literal["D", "W", "M"]  # pandas offsets (일/주/월)


@dataclass(frozen=True)
class MetricSpec:
    mode: MetricMode
    numerator_col: Optional[str] = None
    denominator_col: Optional[str] = None
    metric_col: Optional[str] = None
    as_percent: bool = False  # ratio만 의미 있음


def _coerce_datetime(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col], errors="coerce")
    return out


def _pick_default_date_column(df: pd.DataFrame) -> Optional[str]:
    # 먼저 컬럼명 기반 우선
    candidates = []
    for c in df.columns:
        lc = str(c).lower()
        if any(k in lc for k in ["date", "time", "timestamp", "dt", "day"]):
            candidates.append(c)
    if candidates:
        return str(candidates[0])

    # 다음으로 dtype 기반(이미 datetime 계열)
    for c in df.columns:
        if np.issubdtype(df[c].dtype, np.datetime64):
            return str(c)

    return None


def _infer_numeric_columns(df: pd.DataFrame) -> list[str]:
    cols = []
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(str(c))
    return cols


def _infer_dimension_columns(df: pd.DataFrame, date_col: str) -> list[str]:
    # dimension은 주로 object/category지만, 사용자 선택을 돕기 위해 타입 기반으로만 제안
    cols = []
    for c in df.columns:
        if str(c) == date_col:
            continue
        if pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_categorical_dtype(df[c]):
            cols.append(str(c))
    return cols


@st.cache_data(show_spinner=False)
def make_sample_data(n: int = 8000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    end = pd.Timestamp.today().normalize()
    dates = pd.date_range(end=end, periods=220, freq="D")
    regions = ["서울", "경기", "충청", "전라", "경상", "강원", "제주"]
    channels = ["Organic", "Search", "Ads", "Referral"]
    products = ["A", "B", "C", "D"]

    df = pd.DataFrame(
        {
            "date": rng.choice(dates, size=n),
            "region": rng.choice(regions, size=n),
            "channel": rng.choice(channels, size=n),
            "product": rng.choice(products, size=n),
        }
    )

    # 샘플 숫자: 양수 + 약간의 분포 차이
    base = rng.gamma(shape=2.2, scale=120.0, size=n)
    region_boost = df["region"].map({"서울": 1.15, "경기": 1.05, "충청": 0.95, "전라": 0.9, "경상": 1.0, "강원": 0.85, "제주": 0.8}).astype(float)
    channel_boost = df["channel"].map({"Organic": 0.95, "Search": 1.05, "Ads": 1.1, "Referral": 0.9}).astype(float)

    impressions = (base * region_boost * channel_boost * rng.uniform(1.0, 1.35, size=n)).astype(int)
    clicks = np.floor(impressions * rng.uniform(0.04, 0.12, size=n)).astype(int)
    revenue = (clicks * rng.uniform(0.8, 2.2, size=n) * rng.uniform(60, 110, size=n)).astype(float)

    df["impressions"] = impressions
    df["clicks"] = clicks
    df["revenue"] = revenue

    # ratio 예제를 위한 파생 컬럼(선택): conversion_rate = clicks / impressions
    # (사용자가 "ratio" 모드로 직접 설정해도 되지만, 컬럼 선택 편의 제공)
    df["conversion_rate"] = np.where(df["impressions"] > 0, df["clicks"] / df["impressions"], np.nan)

    return df.sort_values("date").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_csv(uploaded_file: object) -> pd.DataFrame:
    # Streamlit file_uploader는 UploadedFile 객체
    if uploaded_file is None:
        return pd.DataFrame()
    data = uploaded_file.read()
    # csv는 인코딩이 다양할 수 있어, 일단 utf-8-sig를 우선 시도
    text = data.decode("utf-8-sig", errors="replace")
    return pd.read_csv(io.StringIO(text))


def _aggregate_kpi(
    df: pd.DataFrame,
    metric: MetricSpec,
    group_keys: list[str],
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=group_keys + ["kpi_value"])

    # group_keys가 비어있으면 "전체 집계 1행"으로 반환합니다.
    if not group_keys:
        if metric.mode == "count":
            return pd.DataFrame({"kpi_value": [len(df)]})
        if metric.mode == "sum":
            assert metric.metric_col is not None
            return pd.DataFrame({"kpi_value": [df[metric.metric_col].sum()]})
        if metric.mode == "mean":
            assert metric.metric_col is not None
            return pd.DataFrame({"kpi_value": [df[metric.metric_col].mean()]})
        # ratio
        assert metric.numerator_col is not None and metric.denominator_col is not None
        numerator = df[metric.numerator_col].sum()
        denominator = df[metric.denominator_col].sum()
        kpi = numerator / (denominator if denominator != 0 else np.nan)
        if metric.as_percent:
            kpi = kpi * 100.0
        return pd.DataFrame({"kpi_value": [kpi]})

    if metric.mode == "count":
        agg = df.groupby(group_keys, dropna=False).size().reset_index(name="kpi_value")
        return agg

    if metric.mode == "sum":
        assert metric.metric_col is not None
        agg = df.groupby(group_keys, dropna=False)[metric.metric_col].sum().reset_index(name="kpi_value")
        return agg

    if metric.mode == "mean":
        assert metric.metric_col is not None
        agg = df.groupby(group_keys, dropna=False)[metric.metric_col].mean().reset_index(name="kpi_value")
        return agg

    # ratio: sum(numerator)/sum(denominator)
    assert metric.mode == "ratio"
    assert metric.numerator_col is not None and metric.denominator_col is not None
    numerator = df.groupby(group_keys, dropna=False)[metric.numerator_col].sum()
    denominator = df.groupby(group_keys, dropna=False)[metric.denominator_col].sum()
    kpi = numerator / denominator.replace({0: np.nan})
    agg = kpi.reset_index(name="kpi_value")
    if metric.as_percent:
        agg["kpi_value"] = agg["kpi_value"] * 100.0
    return agg


def _format_kpi_value(series: pd.Series) -> str:
    if series.empty:
        return "-"
    val = float(series.iloc[-1])
    if abs(val) >= 1000:
        return f"{val:,.2f}"
    return f"{val:.4f}" if abs(val) < 1 else f"{val:.2f}"


def main() -> None:
    st.title("📊 데이터 대시보드")
    st.caption("CSV 기반 대시보드 템플릿입니다. 기간/차원/지표를 바꿔가며 KPI 카드, 추이 차트, 분포 차트, 상세 표를 확인하세요.")

    with st.sidebar:
        st.header("데이터 입력")

        data_mode = st.radio("데이터 모드", options=["샘플 데이터", "CSV 업로드"], index=0)

        df: pd.DataFrame
        uploaded_df: pd.DataFrame
        if data_mode == "CSV 업로드":
            uploaded = st.file_uploader("CSV 파일 선택", type=["csv"])
            df = load_csv(uploaded)
        else:
            df = make_sample_data()

        if df is None or df.empty:
            st.warning("데이터가 비어 있습니다. CSV 업로드 파일을 확인하거나 샘플 데이터를 선택해 주세요.")
            st.stop()

        st.divider()
        st.header("스키마 선택")

        suggested_date_col = _pick_default_date_column(df)
        date_col = st.selectbox("날짜 컬럼", options=[str(c) for c in df.columns], index=0 if suggested_date_col is None else [str(c) for c in df.columns].index(suggested_date_col))

        df = _coerce_datetime(df, date_col)
        valid_date_mask = df[date_col].notna()
        if valid_date_mask.sum() == 0:
            st.error("선택한 날짜 컬럼에서 유효한 datetime을 변환하지 못했습니다. 날짜 형식을 확인해 주세요.")
            st.stop()

        df = df.loc[valid_date_mask].copy()

        st.divider()
        st.header("기간 필터")

        min_dt = df[date_col].min().date()
        max_dt = df[date_col].max().date()
        default_start = min_dt
        default_end = max_dt

        start_date, end_date = st.date_input("기간", value=(default_start, default_end), min_value=min_dt, max_value=max_dt)
        if not isinstance(start_date, pd.Timestamp) and not isinstance(end_date, pd.Timestamp):
            # streamlit date_input은 tuple(date, date) 반환
            pass

        start_ts = pd.Timestamp(start_date)
        end_ts = pd.Timestamp(end_date)
        if end_ts < start_ts:
            st.error("기간 시작일이 종료일보다 큽니다.")
            st.stop()

        st.divider()
        st.header("지표 설정")

        numeric_cols = _infer_numeric_columns(df)
        if not numeric_cols:
            st.error("숫자 컬럼이 없습니다. metric_col 설정을 위한 numeric 컬럼이 필요합니다.")
            st.stop()

        metric_mode = st.selectbox("KPI 모드", options=["합계(Sum)", "평균(Mean)", "건수(Count)", "비율(Ratio)"], index=0)
        mode_map: dict[str, MetricMode] = {
            "합계(Sum)": "sum",
            "평균(Mean)": "mean",
            "건수(Count)": "count",
            "비율(Ratio)": "ratio",
        }
        metric_mode_val = mode_map[metric_mode]

        metric_spec = None
        if metric_mode_val in {"sum", "mean"}:
            metric_col = st.selectbox("metric 컬럼", options=numeric_cols, index=0)
            metric_spec = MetricSpec(mode=metric_mode_val, metric_col=metric_col)
        elif metric_mode_val == "count":
            metric_spec = MetricSpec(mode="count")
        else:
            numerator_col = st.selectbox("분자(numerator) 컬럼", options=numeric_cols, index=0)
            denominator_col = st.selectbox("분모(denominator) 컬럼", options=numeric_cols, index=1 if len(numeric_cols) > 1 else 0)
            as_percent = st.checkbox("퍼센트 표시(100 곱)", value=False)
            metric_spec = MetricSpec(
                mode="ratio",
                numerator_col=numerator_col,
                denominator_col=denominator_col,
                as_percent=as_percent,
            )

        st.divider()
        st.header("차트 설정")

        time_unit = st.selectbox("추이 집계 단위", options=[("일(D)", "D"), ("주(W)", "W"), ("월(M)", "M")], index=0)
        time_unit_val: TimeUnit = time_unit[1]  # type: ignore[assignment]

        dimension_cols = _infer_dimension_columns(df, date_col=date_col)
        dimension_col = st.selectbox(
            "분포/상세 기준 차원",
            options=(dimension_cols if dimension_cols else [c for c in df.columns if str(c) != date_col])[:15],
            index=0,
        )

        top_n = st.slider("Top N", min_value=5, max_value=30, value=12, step=1)

    # 메인 로직
    df_filtered = df[(df[date_col] >= start_ts) & (df[date_col] <= end_ts)].copy()
    if df_filtered.empty:
        st.warning("해당 기간에 데이터가 없습니다. 기간을 조정해 주세요.")
        st.stop()

    # 이전 기간 계산(같은 길이)
    days = (end_ts.date() - start_ts.date()).days + 1
    prev_end = start_ts - pd.Timedelta(days=1)
    prev_start = prev_end - pd.Timedelta(days=days - 1)
    df_prev = df[(df[date_col] >= prev_start) & (df[date_col] <= prev_end)].copy()

    # KPI 카드용: 전체 범위 집계
    kpi_now = _aggregate_kpi(df_filtered, metric_spec, group_keys=[])  # type: ignore[arg-type]
    kpi_prev = _aggregate_kpi(df_prev, metric_spec, group_keys=[])  # type: ignore[arg-type]

    now_val = float(kpi_now["kpi_value"].iloc[0]) if not kpi_now.empty else np.nan
    prev_val = float(kpi_prev["kpi_value"].iloc[0]) if not kpi_prev.empty else np.nan

    delta = (now_val - prev_val) if (not np.isnan(now_val) and not np.isnan(prev_val)) else np.nan
    delta_pct = (
        (delta / prev_val * 100.0)
        if (not np.isnan(delta) and not np.isnan(prev_val) and not np.isclose(prev_val, 0.0))
        else np.nan
    )

    # KPI 라벨
    if metric_spec.mode == "count":
        metric_label = "건수"
    elif metric_spec.mode == "sum":
        metric_label = f"합계({metric_spec.metric_col})"
    elif metric_spec.mode == "mean":
        metric_label = f"평균({metric_spec.metric_col})"
    else:
        metric_label = f"비율({metric_spec.numerator_col}/{metric_spec.denominator_col})" + ("(%)" if metric_spec.as_percent else "")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("현재 KPI", _format_kpi_value(pd.Series([now_val])))
    if np.isnan(delta):
        c2.metric("이전 기간 대비", "-")
    else:
        suffix = f" ({delta_pct:+.2f}%)" if not np.isnan(delta_pct) else ""
        c2.metric("이전 기간 대비", f"{delta:+,.4f}{suffix}")

    c3.metric("현재 기간 데이터 수", f"{len(df_filtered):,}")
    c4.metric("이전 기간 데이터 수", f"{len(df_prev):,}")

    # 추이 라인 차트: time bucket
    # pandas Grouper frequency: W는 기본이 SUN? 변형에 따라 start day 달라질 수 있어, 단순히 'W' 사용
    df_ts = df_filtered.copy()
    df_ts["__bucket__"] = df_ts[date_col].dt.to_period(time_unit_val).dt.to_timestamp()

    kpi_ts = _aggregate_kpi(df_ts, metric_spec, group_keys=["__bucket__"]).sort_values("__bucket__")
    kpi_ts = kpi_ts.dropna(subset=["kpi_value"])

    st.divider()
    st.subheader("KPI 추이")

    if kpi_ts.empty:
        st.info("추이 차트를 표시할 수 없습니다(지표 계산 결과가 비었습니다).")
    else:
        fig_line = px.line(
            kpi_ts,
            x="__bucket__",
            y="kpi_value",
            markers=True,
            title=metric_label,
        )
        fig_line.update_layout(height=360, xaxis_title="기간", yaxis_title=metric_label)
        st.plotly_chart(fig_line, use_container_width=True)

    # 분포(차원) 차트
    st.subheader("차원별 분포")
    if dimension_col not in df_filtered.columns:
        st.warning("선택한 차원 컬럼이 데이터에 없습니다.")
        st.stop()

    dist = _aggregate_kpi(df_filtered, metric_spec, group_keys=[dimension_col]).sort_values("kpi_value", ascending=False)
    dist = dist.dropna(subset=["kpi_value"])
    if dist.empty:
        st.info("분포 차트를 표시할 수 없습니다.")
        st.stop()

    dist["share"] = dist["kpi_value"] / dist["kpi_value"].sum()

    top_df = dist.head(top_n).copy()
    if len(dist) > top_n:
        others = dist.iloc[top_n:].agg({"kpi_value": "sum", "share": "sum"})
        others_row = pd.DataFrame([{dimension_col: "Others", "kpi_value": float(others["kpi_value"]), "share": float(others["share"])}])
        top_df = pd.concat([top_df, others_row], ignore_index=True)

    fig_bar = px.bar(
        top_df,
        x=dimension_col,
        y="kpi_value",
        text="kpi_value",
        title=f"Top {top_n} {dimension_col} (by {metric_label})",
    )
    fig_bar.update_traces(textposition="outside")
    fig_bar.update_layout(height=420, xaxis_title=dimension_col, yaxis_title=metric_label, showlegend=False)
    st.plotly_chart(fig_bar, use_container_width=True)

    # 상세 표(집계)
    st.subheader("상세 표")
    detail = dist.copy().head(50)
    detail = detail.sort_values("kpi_value", ascending=False)
    # 보기용 포맷
    if metric_spec.mode in {"sum", "mean"}:
        detail["kpi_value"] = detail["kpi_value"].astype(float)
    if "share" in detail.columns:
        detail["share"] = (detail["share"] * 100.0).astype(float)

    detail_show = detail[[dimension_col, "kpi_value", "share"]].rename(columns={"kpi_value": "kpi_value", "share": "share_pct"})

    st.dataframe(detail_show, use_container_width=True, height=360)

    # CSV 다운로드(상세 집계)
    csv_bytes = detail_show.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="상세 집계 CSV 다운로드",
        data=csv_bytes,
        file_name=f"dashboard_{metric_spec.mode}_{dimension_col}_{start_ts.date()}_{end_ts.date()}.csv",
        mime="text/csv",
    )

    st.caption("데이터 대시보드(템플릿) — 지표 정의/결측/기간 비교 방식은 사용자 데이터에 맞게 검증 후 사용하세요.")


main()

