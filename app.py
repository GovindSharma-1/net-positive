"""
STEP 3 - The Streamlit dashboard ("Net Positive").

Run it with:  streamlit run app.py

The dashboard never trains anything. It only reads two files:
  outputs/shots_scored.csv  -> every shot, with the model's xG
  outputs/metrics.json      -> all the accuracy numbers
That keeps the app fast and gives one single source of truth for the results.
"""

import difflib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# 1. One palette, used everywhere
# ---------------------------------------------------------------------------
PITCH = "#0B1410"      # page background
SURFACE = "#13221B"    # cards
BORDER = "#22392C"     # thin lines
GREEN = "#1FD65F"      # accent: grass / good numbers
BLUE = "#4C9AFF"       # second series
AMBER = "#FFC93C"      # third series (Understat benchmark)
RED = "#FF6B6B"        # warnings / bad numbers
TEXT = "#EAF3EE"
MUTED = "#8FA79A"

# Anchored to this file, so the app finds its files no matter which folder it is
# launched from (Streamlit Community Cloud starts it from the repo root).
ROOT = Path(__file__).resolve().parent
SHOTS_CSV = ROOT / "outputs" / "shots_scored.csv"
METRICS_JSON = ROOT / "outputs" / "metrics.json"
CALIB_PNG = ROOT / "outputs" / "calibration.png"
MODEL_JOBLIB = ROOT / "outputs" / "logreg.joblib"

PITCH_LENGTH, PITCH_WIDTH = 105.0, 68.0

st.set_page_config(page_title="Net Positive | xG Dashboard", page_icon="⚽", layout="wide")

# ---------------------------------------------------------------------------
# 2. Look and feel
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;800&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }
    .stApp { background: radial-gradient(1100px 620px at 10% -12%, #123123 0%, #0B1410 58%); }

    .block-container { padding-top: 1.6rem; padding-bottom: 3.5rem; max-width: 1280px; }
    h1, h2, h3, h4 { color: #EAF3EE !important; letter-spacing: -0.015em; }

    /* ---------- sidebar ---------- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F1E17 0%, #0C1712 100%);
        border-right: 1px solid #1C3226;
    }
    section[data-testid="stSidebar"] * { color: #EAF3EE; }
    .brand { display:flex; align-items:center; gap:10px; padding: 4px 0 14px 0; }
    .brand-mark {
        width: 38px; height: 38px; border-radius: 12px;
        background: linear-gradient(135deg, #1FD65F, #0E8F45);
        display:flex; align-items:center; justify-content:center;
        font-size: 20px; box-shadow: 0 6px 18px rgba(31,214,95,0.28);
    }
    .brand-text b { display:block; font-size: 1rem; letter-spacing:-0.01em; }
    .brand-text span { color:#8FA79A; font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase; }

    /* ---------- hero ---------- */
    .hero {
        position: relative; overflow: hidden;
        border: 1px solid #1F3A2B; border-radius: 20px;
        background: linear-gradient(120deg, rgba(31,214,95,0.14) 0%, rgba(19,34,27,0.95) 42%, rgba(11,20,16,0.98) 100%);
        padding: 26px 30px; margin-bottom: 20px;
    }
    .hero svg { position: absolute; right: -30px; top: -20px; opacity: 0.5; }
    .hero .kicker { color:#1FD65F; font-size: 0.72rem; letter-spacing: 0.18em; text-transform: uppercase; font-weight: 600; }
    .hero h1 { margin: 8px 0 4px 0; font-size: 2.35rem; font-weight: 800; line-height: 1.05; }
    .hero p { margin: 0; color: #A9C0B3; font-size: 0.98rem; max-width: 60ch; }
    .tags { margin-top: 14px; }
    .tag {
        display:inline-block; padding: 4px 11px; margin: 0 6px 6px 0; border-radius: 999px;
        font-size: 0.72rem; letter-spacing: 0.02em; color:#B8F3CD;
        border: 1px solid #2A4A38; background: rgba(31,214,95,0.10);
    }

    /* ---------- KPI cards ---------- */
    .kpi {
        position: relative; background: linear-gradient(180deg, #14241C 0%, #0F1C15 100%);
        border: 1px solid #22392C; border-radius: 14px; padding: 15px 16px 14px 18px;
        overflow: hidden; height: 100%;
    }
    .kpi:before {
        content:""; position:absolute; left:0; top:0; bottom:0; width:3px;
        background: var(--accent, #1FD65F);
    }
    .kpi-label { color:#8FA79A; font-size: 0.72rem; letter-spacing: 0.1em; text-transform: uppercase; }
    .kpi-value { color:#EAF3EE; font-size: 1.75rem; font-weight: 700; line-height: 1.2; margin-top: 2px; }
    .kpi-sub { color:#7E968A; font-size: 0.76rem; margin-top: 2px; }

    /* ---------- section headings ---------- */
    .section { margin: 6px 0 10px 0; }
    .section h3 { margin: 0; font-size: 1.15rem; font-weight: 700; }
    .section p { margin: 2px 0 0 0; color:#8FA79A; font-size: 0.86rem; }

    /* ---------- podium ---------- */
    .podium { display:flex; gap:12px; margin: 6px 0 16px 0; flex-wrap: wrap; }
    .podium-card {
        flex:1 1 0; min-width: 0; background: linear-gradient(180deg,#15261E,#101D16);
        border:1px solid #22392C; border-radius:16px; padding:16px 18px; position:relative;
    }
    .podium-card.first { border-color:#2E6B45; box-shadow: 0 8px 26px rgba(31,214,95,0.10); }
    .podium-rank { font-size:0.72rem; color:#1FD65F; letter-spacing:0.14em; text-transform:uppercase; }
    .podium-name { font-size:1.02rem; font-weight:600; margin-top:4px; }
    .podium-value { font-size:1.5rem; font-weight:700; margin-top:2px; }
    .podium-sub { color:#8FA79A; font-size:0.76rem; margin-top:2px; }

    /* ---------- generic card ---------- */
    .card {
        background:#13221B; border:1px solid #22392C; border-radius:14px;
        padding:18px 20px; margin-bottom:14px; height:100%;
    }
    .card h4 { margin:0 0 6px 0; font-size:0.92rem; color:#1FD65F !important; letter-spacing:0.02em; }
    .card p { margin:0; color:#C6D8CD; font-size:0.9rem; line-height:1.55; }

    /* ---------- verdict banner ---------- */
    .verdict {
        border-radius:16px; padding:18px 22px; margin: 4px 0 18px 0;
        background: linear-gradient(100deg, rgba(31,214,95,0.16), rgba(19,34,27,0.9));
        border:1px solid #2E6B45;
    }
    .verdict b { color:#EAF3EE; }
    .verdict p { margin: 4px 0 0 0; color:#BFE6CC; font-size:0.92rem; }

    /* ---------- misc ---------- */
    div[data-testid="stDataFrame"] { border:1px solid #22392C; border-radius:12px; }
    .stTabs [data-baseweb="tab-list"] { gap:6px; }
    .stTabs [data-baseweb="tab"] {
        background:#13221B; border:1px solid #22392C; border-radius:10px; padding:6px 14px;
    }
    .stTabs [aria-selected="true"] { border-color:#2E6B45; }
    hr { border-color:#1C3226; }
    footer, #MainMenu { visibility: hidden; }
    .stSlider label, .stSelectbox label, .stMultiSelect label { color:#A9C0B3 !important; font-size:0.82rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

HERO_SVG = """
<svg width="420" height="260" viewBox="0 0 420 260" fill="none">
  <rect x="6" y="6" width="408" height="248" rx="6" stroke="rgba(234,243,238,0.10)" stroke-width="2"/>
  <line x1="210" y1="6" x2="210" y2="254" stroke="rgba(234,243,238,0.10)" stroke-width="2"/>
  <circle cx="210" cy="130" r="42" stroke="rgba(234,243,238,0.10)" stroke-width="2"/>
  <rect x="6" y="66" width="52" height="128" stroke="rgba(234,243,238,0.10)" stroke-width="2"/>
  <rect x="362" y="66" width="52" height="128" stroke="rgba(234,243,238,0.10)" stroke-width="2"/>
</svg>
"""


# ---------------------------------------------------------------------------
# 3. Loading (with friendly errors instead of crashes)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_shots() -> pd.DataFrame | None:
    if not SHOTS_CSV.exists():
        return None
    df = pd.read_csv(SHOTS_CSV)
    df["is_goal"] = df["is_goal"].astype(int)
    return df


@st.cache_data(show_spinner=False)
def load_metrics() -> dict | None:
    if not METRICS_JSON.exists():
        return None
    return json.loads(METRICS_JSON.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_notes() -> dict | None:
    """Where the data came from (written by data.py)."""
    path = ROOT / "data" / "data_notes.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def load_model():
    """The chosen model, saved by model.py. Only the xG Lab needs it."""
    if not MODEL_JOBLIB.exists():
        return None
    import joblib  # imported here so the rest of the dashboard never needs it

    return joblib.load(MODEL_JOBLIB)


def missing_data_message() -> None:
    st.error("I cannot find the results yet.")
    st.markdown(
        """
        The dashboard reads `outputs/shots_scored.csv` and `outputs/metrics.json`.
        Build them first, in this order:

        ```bash
        python data.py      # downloads the shots from Understat
        python model.py     # trains the models and writes the results
        streamlit run app.py
        ```
        """
    )


# ---------------------------------------------------------------------------
# 4. Small building blocks (keep the pages short and readable)
# ---------------------------------------------------------------------------
def section(title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<div class="section"><h3>{title}</h3><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def kpi(label: str, value: str, sub: str = "", accent: str = GREEN) -> None:
    st.markdown(
        f'<div class="kpi" style="--accent:{accent}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def kpi_row(items: list) -> None:
    """items = [(label, value, sub, accent), ...]"""
    cols = st.columns(len(items))
    for col, (label, value, sub, accent) in zip(cols, items):
        with col:
            kpi(label, value, sub, accent)


def card(title: str, text: str) -> None:
    st.markdown(f'<div class="card"><h4>{title}</h4><p>{text}</p></div>', unsafe_allow_html=True)


def podium(rows: list) -> None:
    """rows = [(rank, name, value, sub), ...] - a nicer version of the top three."""
    html = '<div class="podium">'
    for rank, name, value, sub in rows:
        cls = "podium-card first" if rank == 1 else "podium-card"
        html += (
            f'<div class="{cls}"><div class="podium-rank">#{rank}</div>'
            f'<div class="podium-name">{name}</div>'
            f'<div class="podium-value">{value}</div>'
            f'<div class="podium-sub">{sub}</div></div>'
        )
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 5. Chart helpers
# ---------------------------------------------------------------------------
def style(fig: go.Figure, height: int = 420, legend: bool = True) -> go.Figure:
    """Apply the project's look to any Plotly figure."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT, family="Inter, Segoe UI, sans-serif", size=13),
        margin=dict(l=10, r=10, t=46, b=10),
        height=height,
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=11)),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=BORDER, font_color=TEXT),
    )
    fig.update_xaxes(gridcolor="rgba(34,57,44,0.55)", zeroline=False, linecolor=BORDER)
    fig.update_yaxes(gridcolor="rgba(34,57,44,0.55)", zeroline=False, linecolor=BORDER)
    return fig


def show(fig: go.Figure, height: int = 420, legend: bool = True) -> None:
    st.plotly_chart(style(fig, height, legend), config={"displayModeBar": False})


def pitch_figure() -> go.Figure:
    """A to-scale pitch with mowing stripes, attacking left to right."""
    fig = go.Figure()
    line = dict(color="rgba(234,243,238,0.30)", width=2)

    shapes = []
    # mowing stripes (alternating bands of slightly lighter grass)
    for i in range(10):
        if i % 2 == 0:
            shapes.append(dict(
                type="rect", x0=i * 10.5, y0=0, x1=(i + 1) * 10.5, y1=PITCH_WIDTH,
                line=dict(width=0), fillcolor="rgba(31,214,95,0.045)", layer="below",
            ))

    shapes += [
        dict(type="rect", x0=0, y0=0, x1=PITCH_LENGTH, y1=PITCH_WIDTH, line=line),
        # penalty area (16.5 m deep, 40.32 m wide)
        dict(type="rect", x0=88.5, y0=13.84, x1=105, y1=54.16, line=line),
        # six-yard box (5.5 m deep, 18.32 m wide)
        dict(type="rect", x0=99.5, y0=24.84, x1=105, y1=43.16, line=line),
        # goal mouth
        dict(type="rect", x0=105, y0=30.34, x1=106.6, y1=37.66, line=line,
             fillcolor="rgba(234,243,238,0.06)"),
        # halfway line
        dict(type="line", x0=52.5, y0=0, x1=52.5, y1=PITCH_WIDTH, line=line),
    ]

    # the net: thin lines drawn inside the goal mouth
    net_x, net_y = [], []
    for gx in (105.4, 105.8, 106.2, 106.6):
        net_x += [gx, gx, None]
        net_y += [30.34, 37.66, None]
    for gy in (31.8, 33.3, 34.7, 36.2):
        net_x += [105, 106.6, None]
        net_y += [gy, gy, None]
    fig.add_trace(go.Scatter(
        x=net_x, y=net_y, mode="lines",
        line=dict(color="rgba(234,243,238,0.18)", width=1),
        showlegend=False, hoverinfo="skip",
    ))

    # penalty spot, 11 m from the goal line
    fig.add_trace(go.Scatter(
        x=[94], y=[34], mode="markers",
        marker=dict(size=5, color="rgba(234,243,238,0.5)"),
        showlegend=False, hoverinfo="skip",
    ))

    # the "D": circle of radius 9.15 m around the spot, clipped by the box
    base = np.arccos(5.5 / 9.15)
    theta = np.linspace(np.pi - base, np.pi + base, 60)
    fig.add_trace(go.Scatter(
        x=94 + 9.15 * np.cos(theta), y=34 + 9.15 * np.sin(theta),
        mode="lines", line=dict(color="rgba(234,243,238,0.30)", width=2),
        showlegend=False, hoverinfo="skip",
    ))

    fig.update_layout(shapes=shapes)
    fig.update_xaxes(range=[-2, 108], visible=False, fixedrange=True)
    fig.update_yaxes(range=[-3, 71], visible=False, fixedrange=True,
                     scaleanchor="x", scaleratio=1)
    fig.update_layout(height=540, margin=dict(l=6, r=6, t=6, b=6))
    return fig


# ---------------------------------------------------------------------------
# 6. Data helpers
# ---------------------------------------------------------------------------
def player_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per player per season, with the numbers the dashboard shows."""
    grouped = df.groupby(["season", "player"], observed=True).agg(
        team=("team", lambda s: s.value_counts().index[0]),
        shots=("is_goal", "size"),
        goals=("is_goal", "sum"),
        xg_model=("xg_model", "sum"),
        xg_understat=("xg_understat", "sum"),
        avg_distance=("distance_m", "mean"),
    )
    out = grouped.reset_index()
    out["goals_minus_xg"] = out["goals"] - out["xg_model"]
    out["xg_per_shot"] = out["xg_model"] / out["shots"]
    out["conversion"] = out["goals"] / out["shots"]
    out["conversion_pct"] = out["conversion"] * 100
    return out


def parse_money(value) -> float:
    """Read values like 80000000, '€80m' or '900k' into a number of euros."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = str(value).lower().replace("€", "").replace("£", "").replace("$", "")
    text = text.replace(",", "").replace(" ", "")
    factor = 1.0
    if text.endswith("m"):
        factor, text = 1e6, text[:-1]
    elif text.endswith("k"):
        factor, text = 1e3, text[:-1]
    try:
        return float(text) * factor
    except ValueError:
        return np.nan


def normalise_name(name: str) -> str:
    """'Mohamed Salah' -> 'mohamed salah'; accents and punctuation removed."""
    text = unicodedata.normalize("NFKD", str(name))
    text = text.encode("ascii", "ignore").decode("ascii").lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def match_market_values(values: pd.DataFrame, perf: pd.DataFrame):
    """Match uploaded names to players we have shots for.

    Exact match first (ignoring case, accents, punctuation), then a fuzzy match for
    close spellings. Anything left over is listed with the closest real name suggested.
    """
    lookup = {normalise_name(name): name for name in perf["player"]}
    keys = list(lookup)
    matched, unmatched = [], []

    for row in values.itertuples():
        raw_name = str(row.player)
        norm = normalise_name(raw_name)
        if norm in lookup:
            matched.append({"uploaded_name": raw_name, "matched_player": lookup[norm],
                            "match": "exact", "market_value_eur": row.market_value_eur})
            continue
        close = difflib.get_close_matches(norm, keys, n=1, cutoff=0.87)
        if close:
            matched.append({"uploaded_name": raw_name, "matched_player": lookup[close[0]],
                            "match": "close spelling", "market_value_eur": row.market_value_eur})
        else:
            guess = difflib.get_close_matches(norm, keys, n=1, cutoff=0.6)
            unmatched.append({
                "uploaded_name": raw_name,
                "market_value_eur": row.market_value_eur,
                "closest_player": lookup[guess[0]] if guess else "",
            })
    return matched, unmatched


# ---------------------------------------------------------------------------
# 7. Sidebar: navigation + shared filters
# ---------------------------------------------------------------------------
def sidebar_brand() -> None:
    st.sidebar.markdown(
        '<div class="brand"><div class="brand-mark">⚽</div>'
        '<div class="brand-text"><b>Net Positive</b><span>xG dashboard</span></div></div>',
        unsafe_allow_html=True,
    )


def sidebar_filters(shots: pd.DataFrame):
    st.sidebar.markdown("##### Filters")
    seasons = sorted(shots["season"].unique())
    # Start on the latest season: three seasons of dots on one pitch is a blob.
    picked_seasons = st.sidebar.multiselect("Season", seasons, default=[seasons[-1]])

    if not picked_seasons:
        return shots.iloc[0:0], picked_seasons

    season_df = shots[shots["season"].isin(picked_seasons)]
    teams = sorted(season_df["team"].dropna().unique())
    picked_teams = st.sidebar.multiselect("Team", teams, placeholder="All teams")

    team_df = season_df if not picked_teams else season_df[season_df["team"].isin(picked_teams)]
    players = sorted(team_df["player"].dropna().unique())
    picked_players = st.sidebar.multiselect("Player", players, placeholder="All players")

    filtered = team_df if not picked_players else team_df[team_df["player"].isin(picked_players)]
    return filtered, picked_seasons


# ---------------------------------------------------------------------------
# 8. Page: leaderboard
# ---------------------------------------------------------------------------
def page_leaderboard(df: pd.DataFrame) -> None:
    section("Leaderboard", "Goals minus model xG: positive means the player scored more than "
                           "the chances were worth.")

    if df.empty:
        st.info("No shots match these filters. Try clearing the Team or Player filter.")
        return

    table = player_table(df)
    min_shots = st.slider("Minimum shots", 1, 60, 10,
                          help="Hide players with very few shots, where the numbers are noisy.")

    filtered = table[table["shots"] >= min_shots]
    if filtered.empty:
        st.info(f"Nobody took {min_shots} shots with these filters. Lower the slider.")
        return

    filtered = filtered.sort_values("goals_minus_xg", ascending=False)

    kpi_row([
        ("Players", f"{filtered['player'].nunique():,}", "with enough shots", GREEN),
        ("Shots", f"{int(filtered['shots'].sum()):,}", "in the current filter", BLUE),
        ("Goals", f"{int(filtered['goals'].sum()):,}", f"{filtered['goals'].sum() / filtered['shots'].sum():.1%} of shots", AMBER),
        ("Goals − xG", f"{filtered['goals_minus_xg'].sum():+.1f}", "team finishing vs model", GREEN),
    ])

    # The podium looks across the whole filter, so a player who appears in two
    # seasons is shown once with his seasons added together.
    by_player = (
        filtered.groupby("player", observed=True)
        .agg(goals_minus_xg=("goals_minus_xg", "sum"), shots=("shots", "sum"),
             team=("team", lambda s: s.value_counts().index[0]))
        .reset_index()
        .sort_values("goals_minus_xg", ascending=False)
    )
    top3 = by_player.head(3)
    if len(top3) == 3:
        podium([
            (i + 1, row.player, f"{row.goals_minus_xg:+.1f}",
             f"{row.team} · {int(row.shots)} shots")
            for i, row in enumerate(top3.itertuples())
        ])

    show_table = filtered[["season", "player", "team", "shots", "goals", "xg_model",
                           "xg_understat", "goals_minus_xg", "xg_per_shot", "conversion_pct"]]

    st.dataframe(
        show_table,
        hide_index=True,
        height=400,
        column_config={
            "season": st.column_config.TextColumn("Season"),
            "player": st.column_config.TextColumn("Player", width="medium"),
            "team": st.column_config.TextColumn("Team", width="medium"),
            "shots": st.column_config.NumberColumn("Shots", format="%d"),
            "goals": st.column_config.NumberColumn("Goals", format="%d"),
            "xg_model": st.column_config.NumberColumn("Model xG", format="%.1f"),
            "xg_understat": st.column_config.NumberColumn("Understat xG", format="%.1f"),
            "goals_minus_xg": st.column_config.NumberColumn("Goals − xG", format="%+.1f"),
            "xg_per_shot": st.column_config.NumberColumn("xG / shot", format="%.3f"),
            "conversion_pct": st.column_config.NumberColumn("Conversion %", format="%.1f"),
        },
    )

    st.download_button(
        "Download this table (CSV)",
        show_table.to_csv(index=False).encode("utf-8"),
        file_name="leaderboard.csv",
        mime="text/csv",
    )

    top = filtered.head(12).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=top["goals_minus_xg"],
        y=top["player"] + " (" + top["season"] + ")",
        orientation="h",
        marker=dict(
            color=[GREEN if v >= 0 else RED for v in top["goals_minus_xg"]],
            line=dict(width=0),
        ),
        hovertemplate="%{y}<br>Goals − xG: %{x:+.2f}<extra></extra>",
    ))
    fig.update_layout(title="Most clinical finishers", xaxis_title="Goals − model xG")
    show(fig, height=max(330, 26 * len(top) + 90))


# ---------------------------------------------------------------------------
# 9. Page: interactive shot map
# ---------------------------------------------------------------------------
def page_shot_map(df: pd.DataFrame) -> None:
    section("Shot map", "Every dot is one shot. Bigger dots mean a higher chance. "
                        "The team always attacks left to right.")

    if df.empty:
        st.info("No shots match these filters. Try clearing the Team or Player filter.")
        return

    c1, c2, c3, c4 = st.columns([2.2, 1.6, 1.6, 1])
    players = sorted(df["player"].dropna().unique())
    with c1:
        picked = st.multiselect("Players", players, placeholder="All players")
    with c2:
        colour_by = st.selectbox("Colour by", ["Outcome", "Body part", "Situation", "Team"])
    with c3:
        size_by = st.selectbox("Dot size", ["Model xG", "Same size"])
    with c4:
        goals_only = st.checkbox("Goals only")

    view = df[df["player"].isin(picked)] if picked else df
    if goals_only:
        view = view[view["is_goal"] == 1]

    if view.empty:
        st.info("Nothing to draw yet - those filters removed every shot.")
        return

    palette = [GREEN, BLUE, AMBER, RED, "#A78BFA", "#22D3EE", "#FB923C", "#A3E635"]

    if colour_by == "Outcome":
        view = view.assign(group=np.where(view["is_goal"] == 1, "Goal", "No goal"))
        colours = {"Goal": GREEN, "No goal": "#5A7266"}
    elif colour_by == "Body part":
        view = view.assign(group=view["body_part"])
        colours = {"Right Foot": GREEN, "Left Foot": BLUE, "Head": AMBER, "Other": RED}
    elif colour_by == "Situation":
        view = view.assign(group=view["situation"])
        colours = {"Open Play": GREEN, "From Corner": BLUE, "Set Piece": AMBER,
                   "Direct Freekick": RED, "Other": "#5A7266"}
    else:
        view = view.assign(group=view["team"])
        colours = {}

    fig = pitch_figure()
    for i, (group, part) in enumerate(view.groupby("group", observed=True)):
        colour = colours.get(group) or palette[i % len(palette)]
        # A full season is ~9,000 shots; big dots would merge into a blob.
        base = 6 if len(view) < 3000 else 3.2
        sizes = base + (24 if len(view) < 3000 else 14) * part["xg_model"].to_numpy() \
            if size_by == "Model xG" else max(base, 5)
        hover = [
            f"<b>{row.player}</b> · {row.team}<br>"
            f"{row.minute}' · {row.season} · {row.result}<br>"
            f"Model xG {row.xg_model:.2f} · Understat xG {row.xg_understat:.2f}<br>"
            f"{row.body_part} · {row.situation} · {row.distance_m:.0f} m from goal"
            for row in part.itertuples()
        ]
        fig.add_trace(go.Scattergl(
            x=part["location_x"] * PITCH_LENGTH,
            y=part["location_y"] * PITCH_WIDTH,
            mode="markers",
            name=str(group),
            marker=dict(
                size=sizes, color=colour, opacity=0.62,
                line=dict(width=0.6, color="rgba(11,20,16,0.85)"),
            ),
            hovertext=hover,
            hoverinfo="text",
        ))

    fig.update_layout(title=f"{len(view):,} shots")
    show(fig, height=560)

    kpi_row([
        ("Shots shown", f"{len(view):,}", "in this view", GREEN),
        ("Goals", f"{int(view['is_goal'].sum()):,}", f"{view['is_goal'].mean():.1%} conversion", AMBER),
        ("Model xG total", f"{view['xg_model'].sum():.1f}", "expected goals", BLUE),
        ("Understat xG", f"{view['xg_understat'].sum():.1f}", "benchmark total", MUTED),
    ])


# ---------------------------------------------------------------------------
# 10. Page: xG Lab - a live score from the saved model
# ---------------------------------------------------------------------------
def page_xg_lab(shots: pd.DataFrame) -> None:
    section("xG Lab", "Describe a shot with the controls. The number is the saved "
                      "Logistic Regression model's own probability, not a lookup table.")

    model = load_model()
    if model is None:
        st.info("`outputs/logreg.joblib` is missing, so the Lab is offline. "
                "Run `python model.py` to rebuild it.")
        return

    left, right = st.columns([1, 1.4])
    with left:
        distance = st.slider("Distance to goal (metres)", 5.0, 40.0, 14.0, 0.5)
        angle = st.slider("Angle to goal (degrees)", 3.0, 90.0, 25.0, 1.0)
        body = st.selectbox("Body part", ["Right Foot", "Left Foot", "Head", "Other"])
        situation = st.selectbox("Situation",
                                 ["Open Play", "From Corner", "Set Piece", "Direct Freekick"])

    # A one-row frame with exactly the four columns the model was trained on.
    shot = pd.DataFrame([{
        "distance_m": float(distance),
        "angle_deg": float(angle),
        "body_part": body,
        "situation": situation,
    }])
    prob = float(model.predict_proba(shot)[0, 1])
    league = float(shots["is_goal"].mean()) if shots is not None and not shots.empty else 0.103

    with right:
        kpi_row([
            ("This shot", f"{prob:.1%}", "model probability", GREEN),
            ("League average", f"{league:.1%}", "all shots, 2023-26", MUTED),
            ("Versus average", f"{prob / league:.2f}x", "1.00x = an average shot",
             BLUE if prob >= league else AMBER),
        ])
        bar = go.Figure(go.Bar(
            x=["Your shot", "League average"],
            y=[prob, league],
            marker_color=[GREEN, MUTED],
            text=[f"{prob:.1%}", f"{league:.1%}"],
            textposition="outside",
            width=0.45,
        ))
        bar.update_layout(title="Same scale, so the gap is easy to read",
                          yaxis_range=[0, max(prob, league) * 1.35])
        show(bar, height=300, legend=False)

    # The honest cross-check: what actually happened on similar real shots.
    near = shots[
        (shots["distance_m"].sub(distance).abs() <= 2.0)
        & (shots["angle_deg"].sub(angle).abs() <= 6.0)
        & (shots["body_part"] == body)
    ] if shots is not None and not shots.empty else pd.DataFrame()

    if len(near) >= 20:
        card(
            "Cross-check against real shots",
            f"{len(near):,} real shots were taken within 2 m and 6 degrees of this one, "
            f"with the same body part. They were scored {near['is_goal'].mean():.1%} of the "
            f"time; the model's average score for those same shots is "
            f"{near['xg_model'].mean():.1%}.",
        )
    else:
        card("Cross-check against real shots",
             "Too few real shots are this close in distance, angle and body part to compare "
             "fairly. Try a more common shot.")

    st.caption("The model only knows distance, angle, body part and situation - which is "
               "why a six-yard header and a six-yard tap-in score the same.")


# ---------------------------------------------------------------------------
# 11. Page: player comparison
# ---------------------------------------------------------------------------
def page_compare(df: pd.DataFrame) -> None:
    section("Player comparison", "Compare the chances a player gets with what they do with them.")

    if df.empty:
        st.info("No shots match these filters. Try clearing the Team or Player filter.")
        return

    table = player_table(df)
    options = table.sort_values("shots", ascending=False)["player"].unique().tolist()
    picked = st.multiselect("Players to compare", options, default=options[:3], max_selections=4)

    if len(picked) < 2:
        st.info("Choose at least two players to compare.")
        return

    rows = table[table["player"].isin(picked)]
    combined = rows.groupby("player", observed=True).agg(
        shots=("shots", "sum"), goals=("goals", "sum"),
        xg_model=("xg_model", "sum"), xg_understat=("xg_understat", "sum"),
        avg_distance=("avg_distance", "mean"),
    ).reset_index()
    combined["goals_minus_xg"] = combined["goals"] - combined["xg_model"]
    combined["xg_per_shot"] = combined["xg_model"] / combined["shots"]
    combined["conversion_pct"] = combined["goals"] / combined["shots"] * 100

    st.dataframe(
        combined,
        hide_index=True,
        column_config={
            "player": "Player",
            "shots": st.column_config.NumberColumn("Shots", format="%d"),
            "goals": st.column_config.NumberColumn("Goals", format="%d"),
            "xg_model": st.column_config.NumberColumn("Model xG", format="%.1f"),
            "xg_understat": st.column_config.NumberColumn("Understat xG", format="%.1f"),
            "goals_minus_xg": st.column_config.NumberColumn("Goals − xG", format="%+.1f"),
            "xg_per_shot": st.column_config.NumberColumn("xG / shot", format="%.3f"),
            "conversion_pct": st.column_config.NumberColumn("Conversion %", format="%.1f"),
            "avg_distance": st.column_config.NumberColumn("Avg distance (m)", format="%.1f"),
        },
    )

    tab1, tab2, tab3, tab4 = st.tabs(["Shape of the numbers", "Goals vs xG",
                                     "Quality vs finishing", "Shot maps"])

    with tab1:
        # A radar chart is easy to read if every axis is scaled to the picked players.
        metrics = {
            "Shots": combined["shots"],
            "Goals": combined["goals"],
            "xG": combined["xg_model"],
            "xG per shot": combined["xg_per_shot"],
            "Conversion": combined["conversion_pct"],
            "Goals − xG": combined["goals_minus_xg"],
        }
        fig = go.Figure()
        for i, row in enumerate(combined.itertuples()):
            values = []
            for series in metrics.values():
                low, high = series.min(), series.max()
                scaled = 50.0 if high == low else (getattr(row, series.name) - low) / (high - low) * 100
                values.append(round(float(scaled), 1))
            values.append(values[0])  # close the loop
            fig.add_trace(go.Scatterpolar(
                r=values, theta=list(metrics) + [list(metrics)[0]],
                fill="toself", name=row.player,
                line=dict(color=palette_colour(i), width=2), opacity=0.75,
            ))
        fig.update_layout(
            title="Profile (100 = best of the players you picked)",
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(34,57,44,0.7)",
                                tickfont=dict(color=MUTED, size=9)),
                angularaxis=dict(gridcolor="rgba(34,57,44,0.7)", tickfont=dict(color=TEXT, size=11)),
            ),
        )
        show(fig, height=480)

    with tab2:
        fig = go.Figure()
        fig.add_bar(name="Goals", x=combined["player"], y=combined["goals"], marker_color=GREEN)
        fig.add_bar(name="Model xG", x=combined["player"], y=combined["xg_model"], marker_color=BLUE)
        fig.add_bar(name="Understat xG", x=combined["player"], y=combined["xg_understat"], marker_color=AMBER)
        fig.update_layout(barmode="group", title="Goals compared with expected goals")
        show(fig)

    with tab3:
        fig = go.Figure(go.Scatter(
            x=combined["xg_per_shot"], y=combined["conversion_pct"] / 100,
            mode="markers+text", text=combined["player"], textposition="top center",
            marker=dict(size=18, color=GREEN, opacity=0.85, line=dict(color=TEXT, width=1)),
            hovertemplate="%{text}<br>xG per shot %{x:.3f}<br>Conversion %{y:.1%}<extra></extra>",
        ))
        fig.update_layout(
            title="Chance quality vs finishing",
            xaxis_title="Average xG per shot (quality of the chances)",
            yaxis_title="Goals per shot (finishing)",
            yaxis_tickformat=".0%",
        )
        show(fig)

    with tab4:
        for i, player in enumerate(picked):
            part = df[df["player"] == player]
            fig = pitch_figure()
            fig.add_trace(go.Scatter(
                x=part["location_x"] * PITCH_LENGTH, y=part["location_y"] * PITCH_WIDTH,
                mode="markers", name=player,
                marker=dict(size=6 + 24 * part["xg_model"], color=palette_colour(i),
                            opacity=0.75, line=dict(width=1, color="rgba(11,20,16,0.9)")),
                text=[f"{r.minute}' · xG {r.xg_model:.2f} · {r.result}" for r in part.itertuples()],
                hoverinfo="text",
            ))
            fig.update_layout(title=f"{player} · {len(part)} shots", showlegend=False)
            show(fig, height=430, legend=False)


def palette_colour(i: int) -> str:
    return [GREEN, BLUE, AMBER, RED][i % 4]


# ---------------------------------------------------------------------------
# 11. Page: season trends
# ---------------------------------------------------------------------------
def page_trends(df: pd.DataFrame) -> None:
    section("Season trends", "How chance quality and finishing changed across the seasons.")

    if df.empty:
        st.info("No shots match these filters. Try clearing the Team or Player filter.")
        return

    per_season = df.groupby("season", observed=True).agg(
        shots=("is_goal", "size"), goals=("is_goal", "sum"),
        xg_model=("xg_model", "sum"), xg_understat=("xg_understat", "sum"),
        distance=("distance_m", "mean"),
    ).reset_index()
    per_season["xg_per_shot"] = per_season["xg_model"] / per_season["shots"]
    per_season["conversion_pct"] = per_season["goals"] / per_season["shots"] * 100

    kpi_row([
        (row.season, f"{row.xg_per_shot:.3f}", f"xG per shot · {int(row.shots):,} shots",
         palette_colour(i))
        for i, row in enumerate(per_season.itertuples())
    ])

    fig = go.Figure()
    fig.add_bar(name="Goals", x=per_season["season"], y=per_season["goals"], marker_color=GREEN)
    fig.add_bar(name="Model xG", x=per_season["season"], y=per_season["xg_model"], marker_color=BLUE)
    fig.add_bar(name="Understat xG", x=per_season["season"], y=per_season["xg_understat"], marker_color=AMBER)
    fig.update_layout(barmode="group", title="Goals and expected goals by season")
    show(fig)

    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(go.Scatter(
            x=per_season["season"], y=per_season["xg_per_shot"],
            mode="lines+markers", line=dict(color=GREEN, width=3, shape="spline"),
            marker=dict(size=11), fill="tozeroy", fillcolor="rgba(31,214,95,0.10)",
            hovertemplate="%{x}<br>xG per shot %{y:.3f}<extra></extra>",
        ))
        fig.update_layout(title="Average chance quality", yaxis_title="xG per shot")
        show(fig, height=360, legend=False)

    with c2:
        fig = go.Figure(go.Scatter(
            x=per_season["season"], y=per_season["conversion_pct"],
            mode="lines+markers", line=dict(color=AMBER, width=3, shape="spline"),
            marker=dict(size=11), fill="tozeroy", fillcolor="rgba(255,201,60,0.10)",
            hovertemplate="%{x}<br>Conversion %{y:.1f}%<extra></extra>",
        ))
        fig.update_layout(title="Conversion rate", yaxis_title="Goals per 100 shots")
        show(fig, height=360, legend=False)

    teams = (
        df.groupby(["season", "team"], observed=True)
        .agg(shots=("is_goal", "size"), xg=("xg_model", "mean"))
        .reset_index()
    )
    teams = teams[teams["shots"] >= 100]
    top_teams = teams.groupby("team", observed=True)["xg"].mean().nlargest(6).index.tolist()
    if top_teams:
        fig = go.Figure()
        for i, team in enumerate(top_teams):
            part = teams[teams["team"] == team].sort_values("season")
            fig.add_trace(go.Scatter(
                x=part["season"], y=part["xg"], mode="lines+markers", name=team,
                line=dict(width=2.5, color=palette_colour(i)), marker=dict(size=8),
                hovertemplate=f"{team}<br>%{{x}} · xG per shot %{{y:.3f}}<extra></extra>",
            ))
        fig.update_layout(title="Chance quality for the six best teams", yaxis_title="xG per shot")
        show(fig)

    fig = go.Figure()
    for i, (season, part) in enumerate(df.groupby("season", observed=True)):
        fig.add_trace(go.Box(y=part["distance_m"], name=season, marker_color=palette_colour(i),
                             boxmean=True, line=dict(width=1.5)))
    fig.update_layout(title="How far from goal shots are taken", yaxis_title="Distance (m)",
                      showlegend=False)
    show(fig)


# ---------------------------------------------------------------------------
# 12. Page: model accuracy
# ---------------------------------------------------------------------------
def page_accuracy(metrics: dict | None) -> None:
    section("Model accuracy", "Every number here comes from the test season (2025/26), which was "
                              "never used for training or tuning.")

    if metrics is None:
        st.info("`outputs/metrics.json` is missing. Run `python model.py` to create it.")
        return

    test = metrics["test"]
    chosen = metrics["selected"]["family"]
    label = {"logreg": "Logistic Regression", "xgboost": "XGBoost"}[chosen]
    best = test[chosen]
    benchmark = test["understat_xg"]

    gap = best["log_loss"] - benchmark["log_loss"]
    if gap <= 0:
        verdict = (f"Our {label} beat Understat's own xG on log loss by "
                   f"{abs(gap):.4f} ({abs(gap) / benchmark['log_loss']:.1%}).")
    else:
        verdict = (f"Understat's xG was still better by {gap:.4f} log loss "
                   f"({gap / benchmark['log_loss']:.1%}) - expected, because it sees more "
                   f"information than distance, angle, body part and situation.")
    notes = load_notes()
    source_line = (f"Data: {notes['provider']} · {notes.get('source_label', '')}"
                   if notes else "")
    st.markdown(
        f'<div class="verdict"><b>Test season {metrics["seasons"]["test"]}</b>'
        f'<p>{verdict} The league-average baseline scored '
        f'{test["league_average"]["log_loss"]:.4f}.'
        + (f' <span style="color:#8FA79A">({source_line})</span>' if source_line else "")
        + '</p></div>',
        unsafe_allow_html=True,
    )

    kpi_row([
        ("Chosen model", label, f"chosen on validation log loss", GREEN),
        ("AUC", f"{best['auc']:.3f}", "ranking quality", BLUE),
        ("Log loss", f"{best['log_loss']:.4f}", f"Understat {benchmark['log_loss']:.4f}", AMBER),
        ("Brier", f"{best['brier']:.4f}", f"Understat {benchmark['brier']:.4f}", GREEN),
    ])

    names = {"logreg": "Logistic Regression", "xgboost": "XGBoost",
             "understat_xg": "Understat xG (benchmark)",
             "league_average": "League average (baseline)"}
    table = pd.DataFrame([
        {"model": names[key], "AUC": row["auc"], "Log loss": row["log_loss"],
         "Brier": row["brier"], "shots": row["n_shots"]}
        for key, row in test.items()
    ])
    st.dataframe(
        table, hide_index=True,
        column_config={
            "AUC": st.column_config.NumberColumn(format="%.4f"),
            "Log loss": st.column_config.NumberColumn(format="%.4f"),
            "Brier": st.column_config.NumberColumn(format="%.4f"),
            "shots": st.column_config.NumberColumn("Shots", format="%d"),
        },
    )

    tab1, tab2, tab3, tab4 = st.tabs(["Calibration", "ROC curve", "What the trees learned", "Tuning"])

    with tab1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect",
                                 line=dict(color="#5C7A6A", dash="dash")))
        colours = {"logreg": BLUE, "xgboost": GREEN, "understat_xg": AMBER}
        for key in ("logreg", "xgboost", "understat_xg"):
            points = metrics["calibration"][key]
            fig.add_trace(go.Scatter(
                x=[p["predicted"] for p in points],
                y=[p["actual"] for p in points],
                mode="lines+markers", name=names[key],
                line=dict(color=colours[key], width=2.5),
                marker=dict(size=[5 + p["count"] ** 0.5 / 2 for p in points]),
                customdata=[[p["count"]] for p in points],
                hovertemplate=("Predicted %{x:.2f}<br>Actual %{y:.2f}"
                               "<br>%{customdata[0]} shots<extra></extra>"),
            ))
        fig.update_layout(
            title="Predicted vs actual",
            xaxis_title="Predicted chance of a goal",
            yaxis_title="Actual share of goals",
            yaxis_range=[0, 0.75], xaxis_range=[0, 0.75],
        )
        show(fig, height=480)
        st.caption("Points on the dashed line are honest probabilities. Below the line means "
                   "the model is over-confident; above means under-confident. Bigger dots hold "
                   "more shots.")

    with tab2:
        fig = go.Figure()
        for key in ("logreg", "xgboost", "understat_xg"):
            roc = metrics["roc"][key]
            fig.add_trace(go.Scatter(
                x=roc["fpr"], y=roc["tpr"], mode="lines", name=names[key],
                line=dict(color=colours[key], width=2.5),
                hovertemplate="False positive rate %{x:.2f}<br>True positive rate %{y:.2f}<extra></extra>",
            ))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Coin flip",
                                 line=dict(color="#5C7A6A", dash="dash")))
        fig.update_layout(title="ROC curve", xaxis_title="False positive rate",
                          yaxis_title="True positive rate")
        show(fig, height=480)

    with tab3:
        imp = pd.DataFrame(metrics["feature_importance"]).sort_values("importance")
        fig = go.Figure(go.Bar(
            x=imp["importance"], y=imp["feature"], orientation="h",
            marker=dict(color=GREEN, line=dict(width=0)),
            hovertemplate="%{y}: %{x:.3f}<extra></extra>",
        ))
        fig.update_layout(title="XGBoost feature importance (gain)")
        show(fig, height=380, legend=False)
        st.caption("Gain measures how much each feature improved the trees' predictions.")

    with tab4:
        st.markdown("**Logistic Regression**")
        lr = pd.DataFrame(metrics["validation"]["logreg"])
        st.dataframe(
            lr.rename(columns={"C": "C (regularisation)", "log_loss": "Log loss",
                               "brier": "Brier", "auc": "AUC", "n_shots": "Shots"}),
            hide_index=True,
        )
        st.markdown("**XGBoost**")
        xgb = pd.DataFrame(metrics["validation"]["xgboost"])
        st.dataframe(
            xgb.rename(columns={"max_depth": "Depth", "learning_rate": "Learning rate",
                                "n_estimators": "Trees", "log_loss": "Log loss",
                                "brier": "Brier", "auc": "AUC", "n_shots": "Shots"}),
            hide_index=True,
        )
        st.caption(f"Chosen on validation: **{label}** with {metrics['selected']['config']}")

    if CALIB_PNG.exists():
        with st.expander("The saved calibration image (for your report)"):
            st.image(str(CALIB_PNG))


# ---------------------------------------------------------------------------
# 13. Page: market value
# ---------------------------------------------------------------------------
def page_market(df: pd.DataFrame, seasons: list) -> None:
    section("Market value", "Upload a CSV with `player` and `market_value_eur` to see who is "
                            "over- or under-performing their price tag.")

    with st.expander("What should the CSV look like?"):
        st.code("player,market_value_eur\nErling Haaland,180000000\nBukayo Saka,140000000", language="csv")
        template = "player,market_value_eur\nErling Haaland,180000000\nMohamed Salah,55000000\n"
        st.download_button("Download a template", template,
                           file_name="market_values_template.csv", mime="text/csv")

    upload = st.file_uploader("Market value CSV", type=["csv"])
    if upload is None:
        st.info("No file yet. Upload a CSV above, or download the template and fill it in.")
        return

    try:
        values = pd.read_csv(upload)
    except Exception as exc:  # a broken file should not break the app
        st.error(f"I could not read that file: {exc}")
        return

    values.columns = [str(c).strip().lower() for c in values.columns]
    if "player" not in values.columns or "market_value_eur" not in values.columns:
        st.error("The file needs two columns: `player` and `market_value_eur`. "
                 f"I found: {', '.join(values.columns)}.")
        return

    values["market_value_eur"] = values["market_value_eur"].apply(parse_money)
    values = values.dropna(subset=["player"])

    scope = df[df["season"].isin(seasons)]
    if scope.empty:
        st.warning("No shots for the seasons you selected, so there is nothing to match against.")
        return

    perf = player_table(scope).groupby("player", observed=True).agg(
        team=("team", lambda s: s.value_counts().index[0]),
        shots=("shots", "sum"), goals=("goals", "sum"),
        xg_model=("xg_model", "sum"), xg_understat=("xg_understat", "sum"),
    ).reset_index()
    perf["goals_minus_xg"] = perf["goals"] - perf["xg_model"]
    perf["xg_per_shot"] = perf["xg_model"] / perf["shots"]

    matched_rows, unmatched_rows = match_market_values(values, perf)

    kpi_row([
        ("Rows in file", f"{len(values)}", "after reading", BLUE),
        ("Matched", f"{len(matched_rows)}", "found in the data", GREEN),
        ("Not matched", f"{len(unmatched_rows)}", "see the list below",
         RED if unmatched_rows else GREEN),
    ])

    if matched_rows:
        merged = pd.DataFrame(matched_rows).merge(
            perf, left_on="matched_player", right_on="player", how="left"
        )
        st.markdown("### Matched players")
        st.dataframe(
            merged[["uploaded_name", "matched_player", "match", "team", "market_value_eur",
                    "shots", "goals", "xg_model", "goals_minus_xg", "xg_per_shot"]].sort_values(
                "market_value_eur", ascending=False, na_position="last"),
            hide_index=True,
            column_config={
                "uploaded_name": "Name in file",
                "matched_player": "Matched to",
                "match": "How",
                "team": "Team",
                "market_value_eur": st.column_config.NumberColumn("Market value (EUR)", format="%d"),
                "shots": st.column_config.NumberColumn("Shots", format="%d"),
                "goals": st.column_config.NumberColumn("Goals", format="%d"),
                "xg_model": st.column_config.NumberColumn("Model xG", format="%.1f"),
                "goals_minus_xg": st.column_config.NumberColumn("Goals − xG", format="%+.1f"),
                "xg_per_shot": st.column_config.NumberColumn("xG / shot", format="%.3f"),
            },
        )

        money = merged.dropna(subset=["market_value_eur"])
        if len(money) >= 2:
            metric = st.selectbox("Compare value against",
                                  ["Goals − xG", "xG per shot", "Goals", "Shots"])
            column = {"Goals − xG": "goals_minus_xg", "xG per shot": "xg_per_shot",
                      "Goals": "goals", "Shots": "shots"}[metric]
            fig = go.Figure(go.Scatter(
                x=money["market_value_eur"], y=money[column], mode="markers",
                marker=dict(
                    size=12 + 16 * (money["shots"] / max(money["shots"].max(), 1)),
                    color=GREEN, opacity=0.8, line=dict(color=TEXT, width=1),
                ),
                text=money["matched_player"],
                hovertemplate=("<b>%{text}</b><br>Value €%{x:,.0f}<br>"
                               + metric + " %{y:.2f}<extra></extra>"),
            ))
            # median lines split the chart into four easy-to-read quadrants
            fig.add_vline(x=float(money["market_value_eur"].median()),
                          line=dict(color=BORDER, dash="dot"))
            fig.add_hline(y=float(money[column].median()),
                          line=dict(color=BORDER, dash="dot"))
            fig.update_layout(
                title=f"Market value vs {metric}",
                xaxis_title="Market value (€, log scale)",
                yaxis_title=metric,
            )
            fig.update_xaxes(type="log")
            show(fig, height=470)

    st.markdown("### Names that did not match")
    if not unmatched_rows:
        st.success("Every name in your file was matched.")
    else:
        st.warning(f"{len(unmatched_rows)} name(s) could not be matched to a player in the data.")
        st.dataframe(
            pd.DataFrame(unmatched_rows).rename(columns={
                "uploaded_name": "Name in file",
                "market_value_eur": "Market value (EUR)",
                "closest_player": "Closest player in the data",
            }),
            hide_index=True,
            column_config={"Market value (EUR)": st.column_config.NumberColumn(format="%d")},
        )
        st.caption("Fix the spelling in the CSV, or use the name shown in the last column.")


# ---------------------------------------------------------------------------
# 14. Page: how it works
# ---------------------------------------------------------------------------
def page_how(metrics: dict | None) -> None:
    section("How it works", "A short, plain-English guide to everything behind the numbers.")

    left, right = st.columns(2)
    with left:
        card("1 · The data",
             "Premier League shots from Understat, downloaded with <code>soccerdata</code>, for "
             "2023/24, 2024/25 and 2025/26. Own goals and penalties are removed: neither is a "
             "normal shot.")
        card("2 · What is predicted",
             "For every shot: goal or no goal. The output is a probability - 0.12 means the shot "
             "goes in about 12 times out of 100.")
        card("3 · The features",
             "Only what is known when the shot is taken: distance to goal (metres), the angle "
             "between the posts, the body part, and the situation (open play, corner, set piece, "
             "direct free kick).")
        card("4 · Never look at the answer",
             "Understat's own xG is stored next to every shot but is never an input. It appears "
             "only as the benchmark we try to match.")
    with right:
        card("5 · Train, validate, test",
             "2023/24 trains the models. 2024/25 tunes and chooses between them. 2025/26 is "
             "opened once, at the end, and reported as the final result.")
        card("6 · The two models",
             "Logistic Regression: a curved line turning distance and angle into a probability. "
             "XGBoost: many small trees, each fixing the previous one's mistakes. No class "
             "weights in either.")
        card("7 · The three scores",
             "AUC: can the model rank a goal above a non-goal? Log loss: how surprised it is by "
             "reality. Brier: average squared error of the probability. Lower is better for the "
             "last two.")
        card("8 · Calibration",
             "Group shots by predicted chance and compare with what really happened. If shots "
             "predicted at 20% go in 20% of the time, the model is calibrated.")

    if metrics:
        data = metrics["data"]
        kpi_row([
            ("Shots used", f"{data['total_shots']:,}", "after cleaning", GREEN),
            ("Goals", f"{data['train_goals'] + data['validation_goals'] + data['test_goals']:,}",
             "the target", AMBER),
            ("Train season", metrics["seasons"]["train"], "learns here", BLUE),
            ("Test season", metrics["seasons"]["test"], "reported once", GREEN),
        ])

    st.markdown("### Honest limitations")
    st.markdown(
        "- A shot map does not know who was in the way, or where the goalkeeper was.\n"
        "- One test season is a small sample; small differences between models are noise.\n"
        "- Understat's xG uses more information, so beating it would be surprising.\n"
        "- xG shown for 2023/24 and 2024/25 is fitted on those seasons, so the test season is "
        "the fair comparison."
    )


# ---------------------------------------------------------------------------
# 15. Main app
# ---------------------------------------------------------------------------
def main() -> None:
    sidebar_brand()

    # Built as one unindented string: Markdown treats indented HTML as a code block.
    hero = (
        '<div class="hero">'
        + HERO_SVG.replace("\n", " ")
        + '<div class="kicker">Shot-level expected goals · Premier League</div>'
        + '<h1>Net Positive</h1>'
        + '<p>Expected Goals modelling and player performance in the Premier League - '
          'built from real shots, validated on a season the model never saw.</p>'
        + '<div class="tags">'
          '<span class="tag">Understat data</span>'
          '<span class="tag">2023/24 – 2025/26</span>'
          '<span class="tag">Logistic Regression + XGBoost</span>'
          '<span class="tag">No class weights</span>'
          '</div></div>'
    )
    st.markdown(hero, unsafe_allow_html=True)

    shots = load_shots()
    metrics = load_metrics()
    if shots is None:
        missing_data_message()
        return

    pages = ["Leaderboard", "Shot map", "xG Lab", "Player comparison", "Season trends",
             "Model accuracy", "Market value", "How it works"]
    page = st.sidebar.radio("Page", pages, label_visibility="collapsed")
    st.sidebar.divider()

    if page == "Model accuracy":
        page_accuracy(metrics)
        return
    if page == "How it works":
        page_how(metrics)
        return
    if page == "xG Lab":
        page_xg_lab(shots)
        return

    filtered, seasons = sidebar_filters(shots)
    if not seasons:
        st.warning("Pick at least one season in the sidebar to see anything.")
        return

    st.sidebar.divider()
    st.sidebar.caption(f"{len(filtered):,} shots after filters")
    if metrics:
        st.sidebar.caption(f"Model: {metrics['selected']['family']} · "
                           f"test {metrics['seasons']['test']}")
    notes = load_notes()
    if notes:
        # Always show which file the xG benchmark came from.
        st.sidebar.caption(f"Data: {notes['provider']} · {notes.get('source_label', '')}")

    if page == "Leaderboard":
        page_leaderboard(filtered)
    elif page == "Shot map":
        page_shot_map(filtered)
    elif page == "Player comparison":
        page_compare(filtered)
    elif page == "Season trends":
        page_trends(filtered)
    elif page == "Market value":
        page_market(shots, seasons)


if __name__ == "__main__":
    main()
