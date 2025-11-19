from __future__ import annotations

import math
import sys
import typing
from datetime import date, datetime, timedelta
from typing import Dict, List, Tuple

from typing_extensions import TypedDict as ExtTypedDict

# Altair 5.3 usa TypedDict con argumento "closed" que aún no soporta typing en Python 3.14.
# Reemplazamos la implementación estándar por la de typing_extensions para evitar el TypeError.
if sys.version_info >= (3, 14):
    typing.TypedDict = ExtTypedDict  # type: ignore[attr-defined]

import altair as alt
import pandas as pd
import requests
import streamlit as st


st.set_page_config(
    page_title="Dashboard de Rentabilidad de Fondos",
    page_icon="📈",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Static metadata for the most conocidos fondos Fintualist
# ---------------------------------------------------------------------------
FINTUAL_FUNDS: Dict[str, Dict[str, str | int]] = {
    "Very Conservative Streep": {"id": 15077, "serie": "A"},
    "Conservative Clooney": {"id": 188, "serie": "A"},
    "Moderate Pitt": {"id": 187, "serie": "A"},
    "Risky Norris": {"id": 186, "serie": "A"},
}

RANGE_SHORTCUTS: List[Tuple[str, timedelta | None]] = [
    ("1 Día", timedelta(days=1)),
    ("1 Semana", timedelta(days=7)),
    ("1 Mes", timedelta(days=30)),
    ("3 Meses", timedelta(days=90)),
    ("Year to Date", None),
    ("Último Año", timedelta(days=365)),
    ("5 Años", timedelta(days=1825)),
    ("Máximo", None),
]
SHORTCUT_LABELS = [label for label, _ in RANGE_SHORTCUTS] + ["Personalizado"]
DEFAULT_RANGE_OPTION = "1 Día"
DATE_PICKER_KEY = "date_picker_range"
CUSTOM_RANGE_KEY = "custom_date_range"
RANGE_OPTION_KEY = "horizon_choice"

BASE_URL = "https://fintual.cl/api"
ALT_THEME = alt.theme.get()


def parse_iso_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value).date()
    except ValueError:
        return None


@st.cache_data(ttl=60 * 60)
def fetch_fund_metadata(real_asset_id: int) -> Dict[str, str]:
    resp = requests.get(f"{BASE_URL}/real_assets/{real_asset_id}", timeout=30)
    resp.raise_for_status()
    payload = resp.json()["data"]
    attributes = payload["attributes"]
    last_day = attributes.get("last_day", {}) or {}
    start_date = parse_iso_date(attributes.get("start_date"))
    nav_date = parse_iso_date(last_day.get("date"))
    metadata = {
        "name": attributes["name"],
        "symbol": attributes["symbol"],
        "serie": attributes.get("serie", ""),
        "start_date": start_date,
        "nav_date": nav_date,
        "nav": last_day.get("net_asset_value"),
        "assets": last_day.get("total_net_assets"),
    }
    return metadata


@st.cache_data(ttl=30 * 60)
def fetch_expense_ratio(real_asset_id: int) -> float | None:
    resp = requests.get(f"{BASE_URL}/real_assets/{real_asset_id}/expense_ratio", timeout=30)
    if resp.status_code != 200:
        return None
    data = resp.json().get("data", {}).get("attributes", {})
    return data.get("expense_ratio")


@st.cache_data(ttl=10 * 60, show_spinner=False)
def fetch_series(real_asset_id: int, start: date, end: date) -> pd.DataFrame:
    params = {"from_date": start.isoformat(), "to_date": end.isoformat()}
    url = f"{BASE_URL}/real_assets/{real_asset_id}/days"
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    records = []
    for entry in resp.json().get("data", []):
        attrs = entry["attributes"]
        records.append(
            {
                "date": pd.to_datetime(attrs["date"]),
                "price": attrs["price"],
                "fixed_fee": attrs.get("fixed_fee"),
                "variable_fee": attrs.get("variable_fee"),
            }
        )
    if not records:
        return pd.DataFrame(columns=["date", "price", "return_pct", "cum_return_pct"])
    df = pd.DataFrame(records).sort_values("date")
    df["return_pct"] = df["price"].pct_change() * 100
    df["cum_return_pct"] = (df["price"] / df["price"].iloc[0] - 1.0) * 100
    return df


def get_range_dates(
    option: str,
    available_end: date,
    metadata: Dict[str, str],
    custom_range: Tuple[date, date],
) -> Tuple[date, date]:
    selected_start, selected_end = custom_range
    fund_start: date | None = metadata.get("start_date")
    effective_end = available_end
    if option == "Personalizado":
        end_val = min(selected_end, effective_end)
        start_val = max(selected_start, fund_start) if fund_start else selected_start
        if start_val > end_val:
            start_val, end_val = end_val - timedelta(days=1), end_val
        return start_val, end_val
    if option == "Year to Date":
        start_val = date(effective_end.year, 1, 1)
    elif option == "Máximo":
        start_val = fund_start or selected_start
    elif option == "1 Día":
        start_val = effective_end - timedelta(days=7)
    else:
        delta = next((delta for label, delta in RANGE_SHORTCUTS if label == option), None)
        if delta is None:
            start_val = selected_start
        else:
            start_val = effective_end - delta
    if fund_start:
        start_val = max(start_val, fund_start)
    if start_val > effective_end:
        start_val = effective_end - timedelta(days=1)
    return start_val, effective_end


def compute_indicators(df: pd.DataFrame) -> Dict[str, float]:
    if df.empty or len(df) < 2:
        return {}
    first = df.iloc[0]
    latest = df.iloc[-1]
    prev = df.iloc[-2]
    period_days = (latest["date"] - first["date"]).days
    start_price = float(first["price"])
    latest_price = float(latest["price"])
    period_return = ((latest_price / start_price) - 1.0) * 100
    returns = df["return_pct"].dropna()
    annualized = (
        (latest_price / start_price) ** (365 / period_days) - 1.0
        if period_days > 0
        else 0.0
    )
    rolling_max = df["price"].cummax()
    drawdown = df["price"] / rolling_max - 1.0
    max_drawdown = drawdown.min() * 100
    volatility = returns.std() * math.sqrt(252)
    best_day = returns.max()
    worst_day = returns.min()
    return {
        "latest_price": latest_price,
        "last_change_pct": (latest["price"] / prev["price"] - 1.0) * 100,
        "period_return": period_return,
        "annualized_return": annualized * 100,
        "volatility": volatility,
        "best_day": best_day,
        "worst_day": worst_day,
        "max_drawdown": max_drawdown,
        "period_days": period_days,
        "start_price": start_price,
        "start_date": first["date"].date(),
        "end_date": latest["date"].date(),
    }


def format_currency(value: float) -> str:
    return f"${value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def format_pct(value: float) -> str:
    return f"{value:+.2f}%"


def render_metric_card(title: str, value: str, helper: str, delta: str | None = None, positive: bool = True):
    trend_color = "#16a34a" if positive else "#dc2626"
    arrow = "▲" if positive else "▼"
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-helper">
                {f'<span class="metric-delta" style="color:{trend_color}">{arrow} {delta}</span>' if delta else ''}
                <span>{helper}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_chart(df: pd.DataFrame) -> alt.LayerChart:
    if df.empty:
        return alt.Chart(pd.DataFrame({"x": [], "y": []})).mark_bar()
    df_plot = df.copy()
    if len(df_plot) > 120:
        df_plot = (
            df_plot.set_index("date")
            .resample("W")
            .agg({"price": "last", "return_pct": "mean", "cum_return_pct": "last"})
            .dropna()
            .reset_index()
        )
    min_price = float(df_plot["price"].min())
    base = alt.Chart(df_plot).encode(
        x=alt.X("date:T", axis=alt.Axis(title="", labelAngle=0, format="%d %b %y")),
        tooltip=[
            alt.Tooltip("date:T", title="Fecha"),
            alt.Tooltip("price:Q", title="Valor cuota", format=",.2f"),
            alt.Tooltip("return_pct:Q", title="Retorno diario", format="+.2f"),
            alt.Tooltip("cum_return_pct:Q", title="Retorno acumulado", format="+.2f"),
        ],
    )
    line = base.mark_line(
        color="#2563eb",
        strokeWidth=3,
    ).encode(
        y=alt.Y("price:Q", axis=alt.Axis(title="Valor cuota"))
    )
    area = base.mark_area(
        color=alt.Gradient(
            gradient="linear",
            stops=[
                alt.GradientStop(color="#93c5fd", offset=0),
                alt.GradientStop(color="#eff6ff", offset=1),
            ],
            x1=1,
            x2=1,
            y1=1,
            y2=0,
        ),
        opacity=0.45,
    ).encode(
        y="price:Q",
        y2=alt.value(min_price * 0.98),
    )
    points = base.mark_circle(size=90).encode(
        y=alt.Y("return_pct:Q", axis=alt.Axis(title="Rentabilidad intradía %", orient="right")),
        color=alt.condition("datum.return_pct >= 0", alt.value("#16a34a"), alt.value("#dc2626")),
    )
    return (
        alt.layer(area, line, points)
        .resolve_scale(y="independent")
        .configure_view(
            stroke="#e5e7eb",
            fill="#f8fafc",
        )
        .configure_axis(gridColor="#e5e7eb")
        .configure_legend(disable=True)
    )


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        .metric-card, .chart-card {
            background: #ffffff;
            border-radius: 18px;
            padding: 20px;
            border: 1px solid #f3f4f6;
            box-shadow: 0 5px 20px rgb(15 23 42 / 4%);
        }
        .metric-title {
            font-size: 0.9rem;
            color: #6b7280;
            font-weight: 600;
        }
        .metric-value {
            font-size: 2rem;
            font-weight: 700;
            margin-bottom: 8px;
        }
        .metric-helper {
            display: flex;
            gap: 8px;
            align-items: center;
            color: #9ca3af;
            font-size: 0.85rem;
        }
        .metric-delta {
            font-weight: 600;
        }
        .stRadio > div {
            flex-wrap: wrap;
        }
        .shortcut-label {
            padding: 6px 16px;
            border-radius: 12px;
            border: 1px solid #e5e7eb;
            font-size: 0.9rem;
            font-weight: 600;
            color: #111827;
        }
        .shortcut-selected {
            background: #111827;
            color: #ffffff !important;
            border-color: #111827;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Dashboard de Rentabilidad de Fondos")
st.caption("Análisis detallado de performance y composición para los Fintualist más conocidos.")

controls_col1, controls_col2 = st.columns([2, 3])

with controls_col1:
    fund_options = list(FINTUAL_FUNDS.keys())
    default_fund = "Risky Norris"
    fund_index = fund_options.index(default_fund) if default_fund in fund_options else 0
    fund_label = st.selectbox("Fondo", fund_options, index=fund_index)
    metadata = fetch_fund_metadata(FINTUAL_FUNDS[fund_label]["id"])

with controls_col2:
    data_end_date = metadata.get("nav_date") or date.today()
    min_picker_date = metadata.get("start_date") or (data_end_date - timedelta(days=365 * 5))
    default_start_candidate = data_end_date - timedelta(days=180)
    default_start = max(min_picker_date, default_start_candidate)
    default_range = (default_start, data_end_date)
    stored_custom_range = st.session_state.get(CUSTOM_RANGE_KEY, default_range)
    st.session_state.setdefault(CUSTOM_RANGE_KEY, stored_custom_range)
    current_range_option = st.session_state.get(RANGE_OPTION_KEY, DEFAULT_RANGE_OPTION)
    if current_range_option not in SHORTCUT_LABELS:
        current_range_option = DEFAULT_RANGE_OPTION
        st.session_state[RANGE_OPTION_KEY] = DEFAULT_RANGE_OPTION

range_option_index = SHORTCUT_LABELS.index(current_range_option)
range_option = st.radio(
    "Horizonte",
    SHORTCUT_LABELS,
    horizontal=True,
    index=range_option_index,
    key=RANGE_OPTION_KEY,
)

if range_option == "Personalizado":
    picker_value = st.session_state.get(CUSTOM_RANGE_KEY, default_range)
    custom_dates = st.date_input(
        "Seleccionar fechas",
        value=picker_value,
        min_value=min_picker_date,
        max_value=data_end_date,
        format="DD/MM/YYYY",
        key=DATE_PICKER_KEY,
    )
    if isinstance(custom_dates, tuple):
        custom_range = custom_dates
    else:
        custom_range = (custom_dates, custom_dates)
    st.session_state[CUSTOM_RANGE_KEY] = custom_range
else:
    custom_range = get_range_dates(
        range_option,
        data_end_date,
        metadata,
        st.session_state.get(CUSTOM_RANGE_KEY, default_range),
    )
    st.date_input(
        "Seleccionar fechas",
        value=custom_range,
        min_value=min_picker_date,
        max_value=data_end_date,
        format="DD/MM/YYYY",
        key="date_picker_preview",
        disabled=True,
    )

start_date, end_date = get_range_dates(range_option, data_end_date, metadata, custom_range)
if start_date > end_date:
    start_date, end_date = end_date - timedelta(days=30), end_date
df = fetch_series(FINTUAL_FUNDS[fund_label]["id"], start_date, end_date)
if range_option == "1 Día" and len(df) > 2:
    df = df.tail(2)

if df.empty:
    st.warning("No hay datos para el rango seleccionado. Intenta con otra fecha.")
    st.stop()

metrics = compute_indicators(df)
if not metrics:
    st.warning("Necesitamos al menos dos días con datos para calcular los indicadores. Amplía el rango.")
    st.stop()
expense_ratio = fetch_expense_ratio(FINTUAL_FUNDS[fund_label]["id"])

left_col, right_col = st.columns([1, 3], gap="large")

with left_col:
    render_metric_card(
        "Valor Cuota",
        format_currency(metrics["latest_price"]),
        f"Cierre {metrics['end_date'].strftime('%d-%m-%Y')}",
        delta=format_pct(metrics["last_change_pct"]),
        positive=metrics["last_change_pct"] >= 0,
    )
    render_metric_card(
        "Rentabilidad período",
        format_pct(metrics["period_return"]),
        f"{metrics['period_days']} días · inicio {metrics['start_date'].strftime('%d-%m-%Y')}",
        delta=f"{format_currency(metrics['start_price'])} → {format_currency(metrics['latest_price'])}",
        positive=metrics["period_return"] >= 0,
    )
    extra_lines = [
        f"Volatilidad anualizada: {format_pct(metrics['volatility'])}",
        f"Máx drawdown: {format_pct(metrics['max_drawdown'])}",
    ]
    if expense_ratio is not None:
        extra_lines.append(f"Gasto total estimado: {expense_ratio*100:.2f}%")
    st.markdown(
        "<div class='metric-card'><div class='metric-title'>Indicadores rápidos</div>"
        + "".join(f"<div>{line}</div>" for line in extra_lines)
        + "</div>",
        unsafe_allow_html=True,
    )

with right_col:
    st.markdown(
        "<div class='chart-card'><div class='card-title'>Evolución valor cuota y rentabilidad intradía</div>",
        unsafe_allow_html=True,
    )
    chart = build_chart(df)
    st.altair_chart(chart, use_container_width=True)
    sub_cols = st.columns(3)
    with sub_cols[0]:
        st.metric("Mejor día", format_pct(metrics["best_day"]))
    with sub_cols[1]:
        st.metric("Peor día", format_pct(metrics["worst_day"]))
    with sub_cols[2]:
        st.metric("Rentabilidad anualizada", format_pct(metrics["annualized_return"]))
    st.markdown("</div>", unsafe_allow_html=True)


st.caption(
    "Fuente: Fintual API Real Assets. Valores en CLP. "
    "Para análisis más detallado actualiza el rango o agrega nuevos fondos en el diccionario `FINTUAL_FUNDS`."
)
