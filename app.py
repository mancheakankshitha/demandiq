import json, numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st

st.set_page_config(page_title="DemandIQ | Retail Demand Forecasting", page_icon="📈", layout="wide")
TEAL, ORG, VIO, ROSE, SKY = "#2dd4bf", "#fb923c", "#a78bfa", "#fb7185", "#38bdf8"
st.markdown("""<style>
.block-container{padding-top:3rem;max-width:1400px}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0f2a30 0%,#0b1020 100%);border-right:1px solid #1e3a42}
.hero{background:linear-gradient(120deg,#0f766e 0%,#0e7490 50%,#7c3aed 100%);padding:28px 34px;border-radius:20px;color:#fff;margin-bottom:20px;box-shadow:0 10px 40px rgba(45,212,191,.2)}
.hero h1{margin:0;font-size:2.2rem;letter-spacing:-.5px}.hero p{margin:6px 0 0;opacity:.92}
.kpi{background:linear-gradient(145deg,#12243a,#0e1a2e);border:1px solid #1f3b57;border-radius:16px;padding:18px 20px;border-left:4px solid var(--c)}
.kpi .l{font-size:.78rem;text-transform:uppercase;letter-spacing:.08em;color:#94a3b8}.kpi .v{font-size:1.9rem;font-weight:700;color:#fff;line-height:1.25}.kpi .s{font-size:.8rem;color:#94a3b8}
.insight{background:#0f1d33;border:1px solid #1f3b57;border-radius:12px;padding:12px 16px;margin-bottom:10px}
.chip{display:inline-block;background:#10293a;border:1px solid #1f4a5e;color:#a5f3fc;padding:5px 12px;border-radius:999px;margin:3px 4px 3px 0;font-size:.82rem}
</style>""", unsafe_allow_html=True)

def kpis(items):
    for col, (l, v, s, c) in zip(st.columns(len(items)), items): col.markdown(f'<div class="kpi" style="--c:{c}"><div class="l">{l}</div><div class="v">{v}</div><div class="s">{s}</div></div>', unsafe_allow_html=True)
def show(fig, h=380):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=h, margin=dict(t=50, b=30, l=10, r=10), legend=dict(orientation="h", y=-.2, title_text=""))
    try: st.plotly_chart(fig, width="stretch")
    except TypeError: st.plotly_chart(fig, use_container_width=True)
def hero(t, s): st.markdown(f'<div class="hero"><h1>{t}</h1><p>{s}</p></div>', unsafe_allow_html=True)
def note(t): st.markdown(f'<div class="insight">{t}</div>', unsafe_allow_html=True)
M_ = lambda x: f"${x/1e6:,.1f}M"

@st.cache_data
def load():
    r = lambda f: pd.read_csv(f"outputs/{f}.csv")
    h, b, f = r("weekly_store"), r("backtest"), r("future"); 
    for d in (h, b, f): d["date"] = pd.to_datetime(d["date"])
    return h, b, f, r("dept"), json.load(open("outputs/metrics.json"))
H, B, FU, DEPT, M = load()
BEST = "Ensemble (HW + XGBoost)"; MODELCOL = {"Seasonal Naive": "naive", "Holt-Winters": "holt_winters", "Ridge": "ridge", "XGBoost": "xgboost", BEST: "ensemble"}

with st.sidebar:
    st.markdown("## 📈 DemandIQ"); st.caption("Retail demand forecasting")
    page = st.radio("Navigate", ["🏠 Overview", "🏬 Store Explorer", "🎯 Forecast Accuracy", "🔮 Future Forecast", "🧠 Drivers & Planning"], label_visibility="collapsed")
    st.divider(); b = M["models"][BEST]
    st.caption(f"**Best model:** {BEST}  \n**Store-level WAPE:** {b['wape']}%  \n**Chain-level WAPE:** {M['chain'][BEST]['wape']}%  \n**Data:** {M['n_stores']} stores · {M['start']} → {M['last']}")

if page.startswith("🏠"):
    hero("Retail Demand Forecasting", f"Weekly sales forecasting for {M['n_stores']} Walmart stores · {M['n_rows']:,} store-department records · 26-week forecast horizon")
    tot = H.groupby("date").sales.sum().reset_index(); yr = H.assign(y=H.date.dt.year).groupby("y").sales.sum()
    kpis([("Total sales", M_(H.sales.sum()), f"{M['start']} → {M['last']}", TEAL), ("Avg weekly sales / store", f"${H.sales.mean()/1e3:,.0f}K", f"{M['n_stores']} stores", SKY),
          ("Best model error (WAPE)", f"{M['models'][BEST]['wape']}%", "store-level, 26-wk hold-out", ORG), ("Chain-level error", f"{M['chain'][BEST]['wape']}%", "total of all stores", VIO)])
    st.write(""); f = px.area(tot, x="date", y="sales", title="Total weekly sales across all stores", color_discrete_sequence=[TEAL])
    for k, c, n in [("tg", ORG, "Thanksgiving"), ("xm", ROSE, "Christmas week")]:
        for d in H[H[k] == 1].date.unique(): f.add_vline(x=d, line_dash="dot", line_color=c, opacity=.6)
    show(f, 380); a, b = st.columns(2)
    ts = H.groupby("store").sales.sum().nlargest(10).reset_index(); ts["store"] = "Store " + ts.store.astype(str)
    with a: show(px.bar(ts[::-1], x="sales", y="store", orientation="h", title="Top 10 stores by sales", color="sales", color_continuous_scale=[SKY, TEAL]).update_layout(coloraxis_showscale=False, xaxis_title=None, yaxis_title=None))
    with b: show(px.bar(DEPT.assign(dept="Dept " + DEPT.dept.astype(str))[::-1], x="share", y="dept", orientation="h", title="Top 12 departments (share of sales)", color="share", color_continuous_scale=[VIO, ORG]).update_layout(coloraxis_showscale=False, xaxis_tickformat=".0%", xaxis_title=None, yaxis_title=None))
    st.markdown("".join(f'<span class="chip">{s}</span>' for s in ["Data cleaning", "Store-week aggregation", "Seasonal lag features", "4 models + ensemble", "Time-based 26-week hold-out", "WAPE / MAPE / RMSE", "26-week future forecast", "Prediction intervals"]), unsafe_allow_html=True)

elif page.startswith("🏬"):
    hero("Store Explorer", "Trend, seasonality and holiday patterns for any store")
    s = st.selectbox("Store", sorted(H.store.unique()), format_func=lambda x: f"Store {x}"); d = H[H.store == s]
    kpis([("Store type / size", f"Type {({2: 'A', 1: 'B', 0: 'C'})[int(d.type.iloc[0])]}", f"{d['size'].iloc[0]:,} sq ft", SKY), ("Avg weekly sales", f"${d.sales.mean()/1e3:,.0f}K", "", TEAL), ("Peak week", f"${d.sales.max()/1e3:,.0f}K", str(d.loc[d.sales.idxmax(), 'date'].date()), ORG), ("Lowest week", f"${d.sales.min()/1e3:,.0f}K", str(d.loc[d.sales.idxmin(), 'date'].date()), ROSE)])
    st.write(""); show(px.line(d, x="date", y="sales", title=f"Store {s}: weekly sales", color_discrete_sequence=[TEAL]), 360)
    d = d.assign(year=d.date.dt.year.astype(str), week=d.date.dt.isocalendar().week.astype(int))
    show(px.line(d, x="week", y="sales", color="year", title="Seasonality: same store, year over year", color_discrete_sequence=[SKY, ORG, VIO]), 360)

elif page.startswith("🎯"):
    hero("Forecast Accuracy", f"Models trained up to {M['train_end']} and tested on the next {M['horizon']} weeks ({M['test_start']} → {M['last']}) that they never saw")
    r = pd.DataFrame(M["models"]).T.reset_index().rename(columns={"index": "model"}); r["chain_wape"] = [M["chain"][m]["wape"] for m in r.model]
    kpis([("Best store-level WAPE", f"{M['models'][BEST]['wape']}%", BEST, TEAL), ("MAPE", f"{M['models'][BEST]['mape']}%", "mean % error per store-week", SKY), ("RMSE", f"${M['models'][BEST]['rmse']:,.0f}", "per store-week", ORG),
          ("vs naive baseline", f"{(1-M['models'][BEST]['wape']/M['models']['Seasonal Naive']['wape'])*100:.0f}% lower error", "seasonal naive = last year's sales", VIO)])
    st.write(""); a, b = st.columns(2)
    with a: show(px.bar(r.sort_values("wape", ascending=False), x="wape", y="model", orientation="h", text_auto=".2f", color="wape", color_continuous_scale=[TEAL, ORG, ROSE], title="Store-level WAPE by model (lower is better)").update_layout(coloraxis_showscale=False, xaxis_title="WAPE %", yaxis_title=None))
    with b: show(px.bar(r.sort_values("chain_wape", ascending=False), x="chain_wape", y="model", orientation="h", text_auto=".2f", color="chain_wape", color_continuous_scale=[TEAL, ORG, ROSE], title="Chain-level WAPE (all stores summed)").update_layout(coloraxis_showscale=False, xaxis_title="WAPE %", yaxis_title=None))
    st.dataframe(r.rename(columns={"wape": "WAPE %", "mape": "MAPE %", "rmse": "RMSE $", "bias": "Bias %", "chain_wape": "Chain WAPE %"}), hide_index=True)
    s = st.selectbox("Store (forecast vs actual)", ["All stores (total)"] + sorted(B.store.unique().tolist()), format_func=lambda x: x if isinstance(x, str) else f"Store {x}")
    ms = st.multiselect("Models to show", list(MODELCOL), default=["Seasonal Naive", BEST])
    d = B.groupby("date").sum(numeric_only=True).reset_index() if isinstance(s, str) else B[B.store == s]
    f = go.Figure([go.Scatter(x=d.date, y=d.actual, name="Actual", line=dict(color="#fff", width=4))])
    for m, c in zip(ms, [ROSE, TEAL, VIO, ORG, SKY]): f.add_trace(go.Scatter(x=d.date, y=d[MODELCOL[m]], name=m, line=dict(color=c, width=2, dash="dot" if m == "Seasonal Naive" else "solid")))
    show(f.update_layout(title="Forecast vs actual (hold-out period)"), 400)
    ps = pd.Series(M["per_store_wape"]).rename_axis("store").reset_index(name="wape"); ps["store"] = "S" + ps.store.astype(str)
    show(px.bar(ps, x="store", y="wape", color="wape", color_continuous_scale=[TEAL, ORG, ROSE], title=f"{BEST}: WAPE by store (%)").update_layout(coloraxis_showscale=False), 330)
    note(f"<b>Holiday vs normal weeks:</b> WAPE is {M['hol_err']['holiday weeks']}% in holiday weeks vs {M['hol_err']['normal weeks']}% in normal weeks. The hold-out window (Apr–Oct 2012) contains few major holidays, so peak-season accuracy is not fully tested.")

elif page.startswith("🔮"):
    hero("Future Forecast", f"Next {M['horizon']} weeks ({FU.date.min().date()} → {FU.date.max().date()}) · ensemble of Holt-Winters and XGBoost refit on all history")
    s = st.selectbox("Store", ["All stores (total)"] + sorted(FU.store.unique().tolist()), format_func=lambda x: x if isinstance(x, str) else f"Store {x}")
    hs, fs = (H.groupby("date").sales.sum().reset_index(), FU.groupby("date")[["forecast", "lo", "hi"]].sum().reset_index()) if isinstance(s, str) else (H[H.store == s], FU[FU.store == s])
    hs = hs[hs.date >= hs.date.max() - pd.Timedelta(weeks=60)]; ly = H[H.date.between(FU.date.min() - pd.Timedelta(weeks=52), FU.date.max() - pd.Timedelta(weeks=52))]
    ly = ly.sales.sum() if isinstance(s, str) else ly[ly.store == s].sales.sum(); nxt = fs.forecast.sum()
    kpis([("Forecast, next 26 weeks", M_(nxt) if nxt > 1e6 else f"${nxt/1e3:,.0f}K", "ensemble point forecast", TEAL), ("Same weeks last year", M_(ly) if ly > 1e6 else f"${ly/1e3:,.0f}K", "actual", SKY), ("Expected change", f"{(nxt/ly-1)*100:+.1f}%", "vs last year", ORG), ("Peak forecast week", str(fs.loc[fs.forecast.idxmax(), "date"].date()), "highest expected demand", ROSE)])
    st.write(""); f = go.Figure([go.Scatter(x=hs.date, y=hs.sales, name="History", line=dict(color="#fff", width=2)),
        go.Scatter(x=pd.concat([fs.date, fs.date[::-1]]), y=pd.concat([fs.hi, fs.lo[::-1]]), fill="toself", fillcolor="rgba(45,212,191,.18)", line=dict(width=0), name="80% interval"),
        go.Scatter(x=fs.date, y=fs.forecast, name="Forecast", line=dict(color=TEAL, width=3))])
    show(f.update_layout(title="Weekly sales: history and 26-week forecast"), 420)
    st.download_button("⬇️ Download forecast CSV", FU[FU.store == s].to_csv(index=False) if not isinstance(s, str) else FU.to_csv(index=False), "demand_forecast.csv")
    note("The interval is the 10th–90th percentile of the model's relative errors on the hold-out set. It is an empirical band, not a statistical guarantee.")

else:
    hero("Drivers & Planning", "What moves demand, and how to turn a forecast into inventory decisions")
    rt = H.assign(r=H.sales / H.groupby("store").sales.transform("mean")); base_r = rt[rt.is_hol == 0].r.mean()
    xm_dates = set(H[H.xm == 1].date); pre = rt[(rt.date + pd.Timedelta(days=7)).isin(xm_dates)].r.mean() / base_r - 1
    up = {("Christmas week (Dec 25-31)" if k == "Christmas week" else k): v for k, v in M["uplift"].items()}; up["Week before Christmas"] = round(pre * 100, 1)
    u = pd.Series(up).rename_axis("holiday").reset_index(name="uplift")
    a, b = st.columns(2)
    with a: show(px.bar(u, x="holiday", y="uplift", text_auto=".1f", color="uplift", color_continuous_scale=[ROSE, ORG, TEAL], title="Average sales uplift in holiday weeks vs normal weeks (%)").update_layout(coloraxis_showscale=False, yaxis_title="%"))
    im = pd.DataFrame(M["importance"], columns=["feature", "importance"]).head(10)
    with b: show(px.bar(im[::-1], x="importance", y="feature", orientation="h", color="importance", color_continuous_scale=[VIO, TEAL], title="XGBoost feature importance").update_layout(coloraxis_showscale=False, yaxis_title=None))
    note("<b>Why is Christmas week negative?</b> Walmart flags the week of Dec 25-31, after the main shopping rush. The demand peak is the week <i>before</i> Christmas, which is why the model's top feature is the pre-Christmas flag (pre_xm). Planning stock for the wrong week is a classic forecasting mistake.")
    st.markdown("#### Inventory planning simulator")
    a, b = st.columns(2); lvl = a.slider("Target service level", .80, .99, .95, .01); store = b.selectbox("Store", sorted(FU.store.unique()), format_func=lambda x: f"Store {x}")
    z = {.80: .84, .85: 1.04, .90: 1.28, .95: 1.645, .99: 2.33}; zz = float(np.interp(lvl, list(z), list(z.values())))
    bt = B[B.store == store]; sd = float((bt.actual - bt.ensemble).std()); f_ = FU[FU.store == store].copy(); f_["safety_stock"] = zz * sd; f_["plan_demand"] = f_.forecast + f_.safety_stock
    kpis([("Forecast error (std)", f"${sd/1e3:,.0f}K / week", "from hold-out residuals", SKY), ("Safety buffer", f"${zz*sd/1e3:,.0f}K / week", f"z = {zz:.2f} at {lvl:.0%} service", ORG), ("Plan to stock (26 wks)", f"${f_.plan_demand.sum()/1e6:,.2f}M", "forecast + buffer", TEAL)])
    st.write(""); show(px.line(f_, x="date", y=["forecast", "plan_demand"], title=f"Store {store}: forecast vs planned stock level", color_discrete_sequence=[TEAL, ORG]), 340)
