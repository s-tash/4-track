"""
Youth Unemployment Explorer — ACC102 Track 4
Interactive Streamlit app for global youth unemployment analysis.
Run: streamlit run app.py --server.port 8501
"""

import os
import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np

# ── Page Config (must be FIRST streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Youth Unemployment Explorer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    [data-testid="stSidebar"] {
        background: linear-gradient(160deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
    }
    [data-testid="stSidebar"] * { color: #e0f2f1 !important; }

    [data-testid="metric-container"] {
        background: #f0f7ff;
        border: 1px solid #cce0ff;
        border-radius: 12px;
        padding: 12px;
    }
    [data-testid="metric-container"] label {
        color: #1a4a7a !important;
        font-weight: 600;
        font-size: 0.75rem;
        text-transform: uppercase;
    }
    [data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: #0d47a1 !important;
        font-size: 1.8rem !important;
        font-weight: 700;
    }
    .app-header {
        background: linear-gradient(135deg, #0d47a1 0%, #1565c0 50%, #0288d1 100%);
        border-radius: 14px;
        padding: 24px 32px;
        margin-bottom: 24px;
    }
    .app-header h1 { margin:0; font-size:1.9rem; font-weight:700; color:white; }
    .app-header p  { margin:4px 0 0; font-size:0.95rem; color:#bbdefb; }

    .section-title {
        font-size: 1rem; font-weight: 700; color: #0d47a1;
        border-left: 4px solid #0288d1; padding-left: 10px;
        margin: 6px 0 14px;
    }
    .insight-box {
        background: #e3f2fd; border-left: 4px solid #1976d2;
        border-radius: 0 10px 10px 0;
        padding: 12px 16px; margin: 10px 0;
        font-size: 0.9rem; color: #0d47a1;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0 !important;
        background: #e3f2fd !important;
        color: #1565c0 !important;
        font-weight: 600;
        padding: 8px 18px;
    }
    .stTabs [aria-selected="true"] {
        background: #1565c0 !important;
        color: white !important;
    }
    .footer {
        text-align: center; color: #90a4ae; font-size: 0.75rem;
        margin-top: 36px; padding-top: 14px; border-top: 1px solid #eceff1;
    }
</style>
""", unsafe_allow_html=True)

# ── Chart style ───────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "#f5f9ff",
    "axes.grid":        True,
    "grid.color":       "white",
    "grid.linewidth":   1.2,
    "axes.spines.top":  False,
    "axes.spines.right":False,
})

REGION_COLOURS = {
    "Western Europe":       "#1565c0",
    "Eastern Europe":       "#2e7d32",
    "Latin America":        "#c62828",
    "Asia-Pacific":         "#e65100",
    "Middle East & Africa": "#6a1b9a",
    "South Asia":           "#4e342e",
    "North America":        "#00838f",
    "Other":                "#9e9e9e",
}

SECTOR_COLOURS = {
    "Agriculture": "#2e7d32",
    "Industry":    "#1565c0",
    "Services":    "#e65100",
}

# ── Data ──────────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    base = os.path.dirname(os.path.abspath(__file__))
    youth_raw = pd.read_csv(os.path.join(base, "youth_unemployment_global.csv"))
    gdp_raw   = pd.read_csv(os.path.join(base, "Employment_Unemployment_GDP_data.csv"))

    youth = youth_raw.dropna(subset=["YouthUnemployment"])
    youth = youth[youth["Year"].between(1991, 2022)].copy()

    df = youth.merge(gdp_raw,
                     left_on=["Country","Year"],
                     right_on=["Country Name","Year"],
                     how="inner")

    df["GDP_bn"]    = df["GDP (in USD)"] / 1e9
    df["GDP_log"]   = np.log10(df["GDP (in USD)"].replace(0, np.nan))
    df["Youth_Gap"] = df["YouthUnemployment"] - df["Unemployment Rate"]
    df["Dom_Sector"] = (
        df[["Employment Sector: Agriculture",
            "Employment Sector: Industry",
            "Employment Sector: Services"]]
        .idxmax(axis=1)
        .str.replace("Employment Sector: ", "", regex=False)
    )

    region_map = {
        "Afghanistan":"South Asia","Bangladesh":"South Asia","India":"South Asia",
        "Nepal":"South Asia","Pakistan":"South Asia","Sri Lanka":"South Asia",
        "Albania":"Eastern Europe","Armenia":"Eastern Europe","Azerbaijan":"Eastern Europe",
        "Belarus":"Eastern Europe","Bosnia and Herzegovina":"Eastern Europe",
        "Bulgaria":"Eastern Europe","Croatia":"Eastern Europe","Czech Republic":"Eastern Europe",
        "Estonia":"Eastern Europe","Georgia":"Eastern Europe","Hungary":"Eastern Europe",
        "Kazakhstan":"Eastern Europe","Kosovo":"Eastern Europe","Latvia":"Eastern Europe",
        "Lithuania":"Eastern Europe","Moldova":"Eastern Europe","Montenegro":"Eastern Europe",
        "North Macedonia":"Eastern Europe","Poland":"Eastern Europe","Romania":"Eastern Europe",
        "Russia":"Eastern Europe","Serbia":"Eastern Europe","Slovak Republic":"Eastern Europe",
        "Slovenia":"Eastern Europe","Tajikistan":"Eastern Europe","Turkey":"Eastern Europe",
        "Turkmenistan":"Eastern Europe","Ukraine":"Eastern Europe","Uzbekistan":"Eastern Europe",
        "Australia":"Asia-Pacific","China":"Asia-Pacific","Indonesia":"Asia-Pacific",
        "Japan":"Asia-Pacific","Korea, Rep.":"Asia-Pacific","Malaysia":"Asia-Pacific",
        "Myanmar":"Asia-Pacific","New Zealand":"Asia-Pacific","Philippines":"Asia-Pacific",
        "Thailand":"Asia-Pacific","Vietnam":"Asia-Pacific","Cambodia":"Asia-Pacific",
        "Austria":"Western Europe","Belgium":"Western Europe","Denmark":"Western Europe",
        "Finland":"Western Europe","France":"Western Europe","Germany":"Western Europe",
        "Greece":"Western Europe","Iceland":"Western Europe","Ireland":"Western Europe",
        "Italy":"Western Europe","Luxembourg":"Western Europe","Netherlands":"Western Europe",
        "Norway":"Western Europe","Portugal":"Western Europe","Spain":"Western Europe",
        "Sweden":"Western Europe","Switzerland":"Western Europe","United Kingdom":"Western Europe",
        "Algeria":"Middle East & Africa","Angola":"Middle East & Africa",
        "Bahrain":"Middle East & Africa","Egypt, Arab Rep.":"Middle East & Africa",
        "Ethiopia":"Middle East & Africa","Ghana":"Middle East & Africa",
        "Iran, Islamic Rep.":"Middle East & Africa","Iraq":"Middle East & Africa",
        "Jordan":"Middle East & Africa","Kenya":"Middle East & Africa",
        "Kuwait":"Middle East & Africa","Lebanon":"Middle East & Africa",
        "Morocco":"Middle East & Africa","Nigeria":"Middle East & Africa",
        "Saudi Arabia":"Middle East & Africa","South Africa":"Middle East & Africa",
        "Tunisia":"Middle East & Africa","United Arab Emirates":"Middle East & Africa",
        "Yemen, Rep.":"Middle East & Africa",
        "Argentina":"Latin America","Bolivia":"Latin America","Brazil":"Latin America",
        "Chile":"Latin America","Colombia":"Latin America","Costa Rica":"Latin America",
        "Ecuador":"Latin America","Mexico":"Latin America","Peru":"Latin America",
        "Uruguay":"Latin America","Venezuela, RB":"Latin America",
        "Canada":"North America","United States":"North America",
    }
    df["Region"] = df["Country"].map(region_map).fillna("Other")
    df = df.sort_values(["Country","Year"]).reset_index(drop=True)
    return df

# ── Load ──────────────────────────────────────────────────────────────────────
with st.spinner("Loading data..."):
    df = load_data()

countries_all = sorted(df["Country"].unique().tolist())
regions_all   = [r for r in REGION_COLOURS if r != "Other"]
year_min, year_max = int(df["Year"].min()), int(df["Year"].max())

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Global Filters")
    st.markdown("---")
    year_range = st.slider("Year range",
                           min_value=year_min, max_value=year_max,
                           value=(1995, 2022), step=1)
    selected_regions = st.multiselect("Regions",
                                      options=regions_all,
                                      default=regions_all[:5])
    st.markdown("---")
    st.markdown("### 🔍 Country Comparison")
    country_a = st.selectbox("Country A", countries_all,
                              index=countries_all.index("South Africa")
                              if "South Africa" in countries_all else 0)
    country_b = st.selectbox("Country B", countries_all,
                              index=countries_all.index("Germany")
                              if "Germany" in countries_all else 1)
    st.markdown("---")
    st.markdown("<small>Data: World Bank / ILO · Kaggle · April 2025<br>"
                "ACC102 Track 4 · XJTLU IBSS</small>", unsafe_allow_html=True)

# ── Filter ────────────────────────────────────────────────────────────────────
dff = df[
    df["Year"].between(year_range[0], year_range[1]) &
    df["Region"].isin(selected_regions + ["Other"])
].copy()

latest_year = min(2022, year_range[1])
latest      = dff[dff["Year"] == latest_year].copy()
filt_latest = latest[latest["Region"].isin(selected_regions)]

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
  <h1>📊 Youth Unemployment Explorer</h1>
  <p>Interactive global analysis · regional comparisons · GDP overlay · sector filters · 1991–2022</p>
</div>
""", unsafe_allow_html=True)

# ── KPI Cards ─────────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)
g_avg   = df[df["Year"] == latest_year]["YouthUnemployment"].mean()
g_prev  = df[df["Year"] == latest_year - 1]["YouthUnemployment"].mean()
avg_gap = dff["Youth_Gap"].mean()

if not filt_latest.empty:
    wi = filt_latest["YouthUnemployment"].idxmax()
    bi = filt_latest["YouthUnemployment"].idxmin()
    wc, wr = filt_latest.loc[wi,"Country"], filt_latest.loc[wi,"YouthUnemployment"]
    bc, br = filt_latest.loc[bi,"Country"], filt_latest.loc[bi,"YouthUnemployment"]
else:
    wc = bc = "N/A"; wr = br = 0.0

k1.metric(f"Global Avg ({latest_year})", f"{g_avg:.1f}%",
          f"{g_avg-g_prev:+.1f}pp vs {latest_year-1}", delta_color="inverse")
k2.metric("Highest (filtered)", f"{wr:.1f}%", wc, delta_color="off")
k3.metric("Lowest (filtered)",  f"{br:.1f}%", bc, delta_color="off")
k4.metric("Avg Youth–Adult Gap", f"{avg_gap:.1f}pp", "youth above total")

st.markdown("<br>", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🌍 Global Trend",
    "📦 Regional Breakdown",
    "🔍 Country Comparison",
    "📈 GDP Overlay",
    "🏭 Sector Analysis",
])

# ═══════════════════════ TAB 1 — GLOBAL TREND ═════════════════════════════════
with tab1:
    st.markdown('<div class="section-title">Global Average Youth vs Total Unemployment</div>',
                unsafe_allow_html=True)

    tr = (dff.groupby("Year")["YouthUnemployment"].mean()
            .reset_index().rename(columns={"YouthUnemployment":"AvgYouth"}))
    tt = (dff.groupby("Year")["Unemployment Rate"].mean()
            .reset_index().rename(columns={"Unemployment Rate":"AvgAll"}))
    trend = tr.merge(tt, on="Year")

    if trend.empty:
        st.warning("No data for the selected filters.")
    else:
        fig, ax = plt.subplots(figsize=(12, 4.5))
        ax.fill_between(trend["Year"], trend["AvgYouth"], alpha=0.1, color="#1565c0")
        ax.plot(trend["Year"], trend["AvgYouth"], color="#1565c0", lw=2.5,
                marker="o", ms=4, label="Youth unemployment (avg)")
        ax.plot(trend["Year"], trend["AvgAll"],  color="#e53935", lw=2,
                ls="--", marker="s", ms=3, label="Total unemployment (avg)")
        if year_range[0] <= 2009 <= year_range[1]:
            ax.axvspan(2008, 2010, alpha=0.1, color="grey", label="Financial crisis")
        if year_range[0] <= 2021 <= year_range[1]:
            ax.axvspan(2019.5, 2021, alpha=0.1, color="orange", label="COVID-19")
        ax.set_xlabel("Year", fontsize=11)
        ax.set_ylabel("Unemployment Rate (%)", fontsize=11)
        ax.set_title(f"Global Average Youth vs Total Unemployment ({year_range[0]}–{year_range[1]})",
                     fontsize=12, fontweight="bold")
        ax.legend(fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        peak = trend.loc[trend["AvgYouth"].idxmax()]
        mult = (trend["AvgYouth"] / trend["AvgAll"]).mean()
        st.markdown(f"""<div class="insight-box">
        <b>Key insight:</b> Youth unemployment peaked at <b>{peak['AvgYouth']:.1f}%</b>
        in <b>{int(peak['Year'])}</b>. On average, youth unemployment runs
        <b>{mult:.1f}x</b> the total adult rate across the selected period —
        a structural gap that persists through every boom and bust.
        </div>""", unsafe_allow_html=True)

        with st.expander("📋 Show data table"):
            st.dataframe(trend.rename(columns={"AvgYouth":"Avg Youth (%)","AvgAll":"Avg Total (%)"})
                              .set_index("Year").round(2), use_container_width=True)

# ═══════════════════════ TAB 2 — REGIONAL ════════════════════════════════════
with tab2:
    cl, cr = st.columns(2)

    with cl:
        st.markdown('<div class="section-title">Distribution by Region</div>', unsafe_allow_html=True)
        if filt_latest.empty:
            st.warning("No data. Adjust sidebar filters.")
        else:
            rorder = (filt_latest.groupby("Region")["YouthUnemployment"]
                      .median().sort_values(ascending=False).index.tolist())
            fig2, ax2 = plt.subplots(figsize=(7, 4.5))
            sns.boxplot(data=filt_latest, y="Region", x="YouthUnemployment",
                        order=rorder, palette=REGION_COLOURS,
                        width=0.5, linewidth=1.2, ax=ax2)
            ax2.set_xlabel("Youth Unemployment Rate (%)", fontsize=10)
            ax2.set_ylabel("")
            ax2.set_title(f"Youth Unemployment by Region ({latest_year})", fontsize=11, fontweight="bold")
            plt.tight_layout()
            st.pyplot(fig2)
            plt.close()

    with cr:
        st.markdown('<div class="section-title">Regional Trends Over Time</div>', unsafe_allow_html=True)
        rt = (dff[dff["Region"].isin(selected_regions)]
              .groupby(["Year","Region"])["YouthUnemployment"].mean().reset_index())
        fig3, ax3 = plt.subplots(figsize=(7, 4.5))
        for reg in selected_regions:
            sub = rt[rt["Region"] == reg]
            if not sub.empty:
                ax3.plot(sub["Year"], sub["YouthUnemployment"],
                         label=reg, color=REGION_COLOURS.get(reg,"#999"),
                         lw=1.8, marker="o", ms=2.5)
        ax3.set_xlabel("Year", fontsize=10)
        ax3.set_ylabel("Avg Youth Unemployment (%)", fontsize=10)
        ax3.set_title("Regional Trends Over Time", fontsize=11, fontweight="bold")
        ax3.legend(fontsize=7.5, loc="upper right")
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close()

    st.markdown('<div class="section-title">Country Rankings</div>', unsafe_allow_html=True)
    rk1, rk2 = st.columns(2)
    with rk1:
        st.markdown("**🔴 Top 5 Highest**")
        st.dataframe(
            filt_latest.nlargest(5,"YouthUnemployment")[["Country","Region","YouthUnemployment"]]
            .rename(columns={"YouthUnemployment":"Youth Unemp (%)"}).round(1).reset_index(drop=True),
            use_container_width=True, hide_index=True)
    with rk2:
        st.markdown("**🟢 Top 5 Lowest**")
        st.dataframe(
            filt_latest.nsmallest(5,"YouthUnemployment")[["Country","Region","YouthUnemployment"]]
            .rename(columns={"YouthUnemployment":"Youth Unemp (%)"}).round(1).reset_index(drop=True),
            use_container_width=True, hide_index=True)

# ═══════════════════════ TAB 3 — COUNTRY COMPARISON ══════════════════════════
with tab3:
    st.markdown('<div class="section-title">Side-by-Side Country Comparison</div>', unsafe_allow_html=True)

    da = df[(df["Country"] == country_a) & df["Year"].between(*year_range)].copy()
    db = df[(df["Country"] == country_b) & df["Year"].between(*year_range)].copy()

    if da.empty or db.empty:
        st.warning("One or both countries have no data in the selected year range.")
    else:
        fig4, ax4 = plt.subplots(figsize=(12, 4.5))
        ax4.plot(da["Year"], da["YouthUnemployment"], color="#1565c0", lw=2.5,
                 marker="o", ms=4, label=f"{country_a} — Youth")
        ax4.plot(da["Year"], da["Unemployment Rate"],  color="#1565c0", lw=1.5,
                 ls="--", alpha=0.5, label=f"{country_a} — Total")
        ax4.plot(db["Year"], db["YouthUnemployment"], color="#c62828", lw=2.5,
                 marker="s", ms=4, label=f"{country_b} — Youth")
        ax4.plot(db["Year"], db["Unemployment Rate"],  color="#c62828", lw=1.5,
                 ls="--", alpha=0.5, label=f"{country_b} — Total")
        ax4.set_xlabel("Year", fontsize=11)
        ax4.set_ylabel("Unemployment Rate (%)", fontsize=11)
        ax4.set_title(f"{country_a} vs {country_b}: Youth & Total Unemployment",
                      fontsize=12, fontweight="bold")
        ax4.legend(fontsize=9)
        plt.tight_layout()
        st.pyplot(fig4)
        plt.close()

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"{country_a} Avg Youth",  f"{da['YouthUnemployment'].mean():.1f}%")
        m2.metric(f"{country_a} Avg Gap",    f"{da['Youth_Gap'].mean():.1f}pp")
        m3.metric(f"{country_b} Avg Youth",  f"{db['YouthUnemployment'].mean():.1f}%")
        m4.metric(f"{country_b} Avg Gap",    f"{db['Youth_Gap'].mean():.1f}pp")

        st.markdown('<div class="section-title">Employment Sector Mix</div>', unsafe_allow_html=True)
        sectors = ["Employment Sector: Agriculture","Employment Sector: Industry","Employment Sector: Services"]
        labels  = ["Agriculture","Industry","Services"]
        x       = np.arange(3)
        fig5, ax5 = plt.subplots(figsize=(8, 3.8))
        ax5.bar(x - 0.2, [da[s].mean() for s in sectors], 0.38,
                label=country_a, color="#1565c0", alpha=0.85)
        ax5.bar(x + 0.2, [db[s].mean() for s in sectors], 0.38,
                label=country_b, color="#c62828", alpha=0.85)
        ax5.set_xticks(x); ax5.set_xticklabels(labels, fontsize=11)
        ax5.set_ylabel("Share of Employment (%)", fontsize=10)
        ax5.set_title("Employment Sector Mix (period average)", fontsize=11, fontweight="bold")
        ax5.legend(fontsize=9)
        plt.tight_layout()
        st.pyplot(fig5)
        plt.close()

        with st.expander("📋 Raw data"):
            st.dataframe(
                pd.concat([
                    da[["Country","Year","YouthUnemployment","Unemployment Rate","Youth_Gap","GDP_bn","Dom_Sector"]],
                    db[["Country","Year","YouthUnemployment","Unemployment Rate","Youth_Gap","GDP_bn","Dom_Sector"]],
                ]).round(2), use_container_width=True, hide_index=True)

# ═══════════════════════ TAB 4 — GDP OVERLAY ═════════════════════════════════
with tab4:
    st.markdown('<div class="section-title">Dual-Axis: Youth Unemployment vs GDP Over Time</div>',
                unsafe_allow_html=True)

    gdp_country = st.selectbox("Select country", countries_all,
                                index=countries_all.index("Brazil")
                                if "Brazil" in countries_all else 0,
                                key="gdp_c")
    gdp_yr = st.slider("Year range", year_min, year_max, (2000, 2022), key="gdp_yr")

    dc = df[(df["Country"] == gdp_country) & df["Year"].between(*gdp_yr)].copy()

    if dc.empty:
        st.warning(f"No data for {gdp_country} in this range.")
    else:
        fig6, ax6 = plt.subplots(figsize=(12, 4.5))
        ax6.fill_between(dc["Year"], dc["YouthUnemployment"], alpha=0.1, color="#1565c0")
        ln1 = ax6.plot(dc["Year"], dc["YouthUnemployment"],
                       color="#1565c0", lw=2.5, marker="o", ms=4,
                       label="Youth Unemployment (%)")
        ax6.set_ylabel("Youth Unemployment (%)", fontsize=11, color="#1565c0")
        ax6.tick_params(axis="y", labelcolor="#1565c0")

        ax6b = ax6.twinx()
        ln2 = ax6b.plot(dc["Year"], dc["GDP_bn"],
                        color="#e65100", lw=2.2, ls="--", marker="s", ms=3,
                        label="GDP (billion USD)")
        ax6b.set_ylabel("GDP (billion USD)", fontsize=11, color="#e65100")
        ax6b.tick_params(axis="y", labelcolor="#e65100")
        ax6b.spines["right"].set_visible(True)
        ax6b.spines["right"].set_edgecolor("#e65100")
        ax6b.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda v, _: f"${v:,.0f}B"))

        ax6.set_xlabel("Year", fontsize=11)
        ax6.set_title(f"{gdp_country}: Youth Unemployment vs GDP ({gdp_yr[0]}–{gdp_yr[1]})",
                      fontsize=12, fontweight="bold")
        lines  = ln1 + ln2
        ax6.legend(lines, [l.get_label() for l in lines], fontsize=9, loc="upper left")
        plt.tight_layout()
        st.pyplot(fig6)
        plt.close()

    # Cross-country scatter
    st.markdown('<div class="section-title">Cross-Country Scatter: GDP vs Youth Unemployment</div>',
                unsafe_allow_html=True)
    scat_yr = st.slider("Scatter year", year_min, year_max, 2019, key="scat_yr")
    scat = df[(df["Year"] == scat_yr) & df["Region"].isin(selected_regions)]\
              .dropna(subset=["GDP_log","YouthUnemployment"])

    if scat.empty:
        st.warning("No data for this year / region selection.")
    else:
        fig7, ax7 = plt.subplots(figsize=(12, 4.5))
        for reg, grp in scat.groupby("Region"):
            ax7.scatter(grp["GDP_log"], grp["YouthUnemployment"],
                        label=reg, color=REGION_COLOURS.get(reg,"#999"),
                        alpha=0.78, s=65, edgecolors="white", lw=0.5)
        xv = scat["GDP_log"].values; yv = scat["YouthUnemployment"].values
        z  = np.polyfit(xv, yv, 1)
        xs = np.linspace(xv.min(), xv.max(), 200)
        ax7.plot(xs, np.poly1d(z)(xs), "k--", lw=1.2, alpha=0.45, label="Trend")
        r = np.corrcoef(xv, yv)[0, 1]
        ax7.text(0.04, 0.95, f"Pearson r = {r:.2f}",
                 transform=ax7.transAxes, fontsize=11, va="top",
                 color="#222", fontweight="bold")
        ax7.set_xlabel("log₁₀ GDP (USD)", fontsize=11)
        ax7.set_ylabel("Youth Unemployment (%)", fontsize=11)
        ax7.set_title(f"GDP vs Youth Unemployment — {scat_yr}", fontsize=12, fontweight="bold")
        ax7.legend(fontsize=8, loc="upper right")
        plt.tight_layout()
        st.pyplot(fig7)
        plt.close()

        st.markdown(f"""<div class="insight-box">
        <b>Pearson r = {r:.2f}</b> — a
        <b>{"weak" if abs(r) < 0.3 else "moderate"} negative</b> association in {scat_yr}.
        Wealthier economies tend to have lower youth unemployment, but GDP alone explains
        only a small share of the variation.
        </div>""", unsafe_allow_html=True)

# ═══════════════════════ TAB 5 — SECTOR ANALYSIS ═════════════════════════════
with tab5:
    sl, sr = st.columns(2)

    sec_data = dff[dff["Region"].isin(selected_regions)].copy()

    with sl:
        st.markdown('<div class="section-title">Youth–Adult Gap by Dominant Sector</div>',
                    unsafe_allow_html=True)
        if sec_data.empty:
            st.warning("No data for selected filters.")
        else:
            sg = (sec_data.groupby("Dom_Sector")["Youth_Gap"]
                  .agg(["median","mean","count"]).reset_index()
                  .rename(columns={"Dom_Sector":"Sector","median":"Median Gap (pp)",
                                   "mean":"Mean Gap (pp)","count":"Observations"})
                  .sort_values("Median Gap (pp)", ascending=False))

            fig8, ax8 = plt.subplots(figsize=(7, 3.8))
            bars = ax8.barh(sg["Sector"], sg["Median Gap (pp)"],
                            color=[SECTOR_COLOURS.get(s,"#999") for s in sg["Sector"]],
                            alpha=0.87, height=0.45)
            for bar, val in zip(bars, sg["Median Gap (pp)"]):
                ax8.text(val + 0.1, bar.get_y() + bar.get_height() / 2,
                         f"{val:.1f} pp", va="center", fontsize=11, fontweight="bold")
            ax8.set_xlabel("Median Youth–Adult Gap (pp)", fontsize=10)
            ax8.set_title("Youth–Adult Gap by Dominant Sector", fontsize=11, fontweight="bold")
            plt.tight_layout()
            st.pyplot(fig8)
            plt.close()
            st.dataframe(sg.set_index("Sector").round(2), use_container_width=True)

    with sr:
        st.markdown('<div class="section-title">Global Sector Mix Over Time</div>',
                    unsafe_allow_html=True)
        sm = (dff.groupby("Year")[
                  ["Employment Sector: Agriculture",
                   "Employment Sector: Industry",
                   "Employment Sector: Services"]
              ].mean().reset_index())
        sm.columns = ["Year","Agriculture","Industry","Services"]

        fig9, ax9 = plt.subplots(figsize=(7, 3.8))
        ax9.stackplot(sm["Year"],
                      sm["Agriculture"], sm["Industry"], sm["Services"],
                      labels=["Agriculture","Industry","Services"],
                      colors=["#2e7d32","#1565c0","#e65100"], alpha=0.75)
        ax9.set_xlabel("Year", fontsize=10)
        ax9.set_ylabel("Avg Employment Share (%)", fontsize=10)
        ax9.set_title("Global Employment Sector Mix Over Time", fontsize=11, fontweight="bold")
        ax9.legend(loc="lower left", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig9)
        plt.close()

        st.markdown("""<div class="insight-box">
        <b>Reading this chart:</b> Services have grown as the dominant sector globally
        over 30 years while Agriculture has declined. Services-dominant economies show
        a <b>larger youth–adult unemployment gap</b> because young workers face stiffer
        competition for formal service-sector roles than in informal agriculture.
        </div>""", unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
  Youth Unemployment Explorer &middot; ACC102 Track 4 &middot;
  Xi'an Jiaotong-Liverpool University &middot; IBSS 2024–25<br>
  Data: World Bank / ILO via Kaggle &middot; Accessed April 2025
</div>
""", unsafe_allow_html=True)
