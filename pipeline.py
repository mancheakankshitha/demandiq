"""DemandIQ pipeline: weekly store-level demand forecasting on real Walmart data.
Models: Seasonal Naive (baseline) vs Holt-Winters vs Ridge vs XGBoost vs Ensemble, evaluated on a 26-week time-based hold-out;
then the best-performing ensemble is refit on all history to forecast the next 26 weeks."""
import json, os, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from xgboost import XGBRegressor

if not os.path.exists("data/walmart.csv"):
    import download_data  # noqa
os.makedirs("outputs", exist_ok=True)
HOL = {"sb": ["2010-02-12", "2011-02-11", "2012-02-10", "2013-02-08"], "ld": ["2010-09-10", "2011-09-09", "2012-09-07", "2013-09-06"],
       "tg": ["2010-11-26", "2011-11-25", "2012-11-23", "2013-11-29"], "xm": ["2010-12-31", "2011-12-30", "2012-12-28", "2013-12-27"]}
HOL = {k: pd.to_datetime(v) for k, v in HOL.items()}
H = 26  # forecast horizon / hold-out length (weeks)

raw = pd.read_csv("data/walmart.csv", usecols=["Store", "Dept", "Date", "Weekly_Sales", "Type", "Size"]); raw["Date"] = pd.to_datetime(raw.Date)
wk = raw.groupby(["Store", "Date"]).agg(sales=("Weekly_Sales", "sum"), type=("Type", "first"), size=("Size", "first")).reset_index()
print(f"{len(raw):,} store-dept rows -> {len(wk):,} store-weeks | {wk.Store.nunique()} stores | {wk.Date.min().date()} to {wk.Date.max().date()}")
dept = raw.groupby("Dept").Weekly_Sales.sum().sort_values(ascending=False); dept = (dept / dept.sum()).head(12).reset_index(); dept.columns = ["dept", "share"]; dept.to_csv("outputs/dept.csv", index=False)

P = wk.pivot(index="Date", columns="Store", values="sales"); last = P.index.max()
full = pd.date_range(P.index.min(), periods=len(P) + H, freq="7D"); P = P.reindex(full); P.index.name = "date"
stores = P.columns.tolist(); meta = wk.groupby("Store").agg(type=("type", "first"), size=("size", "first"))
F = P.reset_index().melt(id_vars="date", var_name="store", value_name="sales")
for k in (51, 52, 53): F[f"l{k}"] = P.shift(k).values.ravel(order="F")
F["type"] = F.store.map(meta["type"]).map({"A": 2, "B": 1, "C": 0}); F["size"] = F.store.map(meta["size"]) / 1e5
F["wk"] = F.date.dt.isocalendar().week.astype(int); F["month"] = F.date.dt.month
for k, d in HOL.items(): F[k] = F.date.isin(d).astype(int); F["pre_" + k] = (F.date + pd.Timedelta(days=7)).isin(d).astype(int)
F["is_hol"] = F[list(HOL)].max(axis=1)
FEATS = ["l52r", "l5153r", "logbase", "wk", "month", "type", "size", "is_hol", "sb", "ld", "tg", "xm", "pre_sb", "pre_ld", "pre_tg", "pre_xm"]

def feats(d, base):
    d = d.copy(); b = d.store.map(base); d["l52r"] = d.l52 / b; d["l5153r"] = (d.l51 + d.l53) / 2 / b; d["logbase"] = np.log(b); return d, b
def fit_models(train_end):
    tr = F[(F.date <= train_end) & F.sales.notna() & F.l52.notna()]; base = F[(F.date <= train_end) & F.sales.notna()].groupby("store").sales.mean()
    X, b = feats(tr, base); y = tr.sales / b
    xgb = XGBRegressor(n_estimators=500, max_depth=4, learning_rate=.04, subsample=.8, colsample_bytree=.8, min_child_weight=3, random_state=42, n_jobs=-1).fit(X[FEATS], y)
    rdg = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X[FEATS].fillna(1), y)
    return xgb, rdg, base
def metrics(a, p):
    a, p = np.asarray(a), np.asarray(p); return dict(wape=round(float(np.abs(a - p).sum() / a.sum() * 100), 2), mape=round(float((np.abs(a - p) / a).mean() * 100), 2), rmse=round(float(np.sqrt(((a - p) ** 2).mean())), 0), bias=round(float((p - a).sum() / a.sum() * 100), 2))

# ---------- 1. backtest on last 26 weeks ----------
test_dates = P.index[P.index <= last][-H:]; train_end = test_dates[0] - pd.Timedelta(days=7)
xgb, rdg, base = fit_models(train_end)
T = F[F.date.isin(test_dates)].copy(); X, b = feats(T, base)
T["naive"] = T.l52; T["ridge"] = rdg.predict(X[FEATS].fillna(1)) * b; T["xgboost"] = xgb.predict(X[FEATS]) * b
hw = {}
for s in stores:
    y = P.loc[P.index <= train_end, s].dropna()
    try: hw[s] = ExponentialSmoothing(y.values, trend="add", damped_trend=True, seasonal="mul", seasonal_periods=52, initialization_method="estimated").fit().forecast(H)
    except Exception: hw[s] = T[T.store == s].sort_values("date").l52.values
T["holt_winters"] = [hw[s][list(test_dates).index(d)] for s, d in zip(T.store, T.date)]
T["ensemble"] = (T.holt_winters + T.xgboost) / 2
MODELS = [("Seasonal Naive", "naive"), ("Holt-Winters", "holt_winters"), ("Ridge", "ridge"), ("XGBoost", "xgboost"), ("Ensemble (HW + XGBoost)", "ensemble")]
res = {n: metrics(T.sales, T[c]) for n, c in MODELS}
tot = T.groupby("date")[["sales", "naive", "holt_winters", "ridge", "xgboost", "ensemble"]].sum()
chain = {n: metrics(tot.sales, tot[c]) for n, c in MODELS}
for n in res: print(f"{n:15s} store-level WAPE {res[n]['wape']:5.2f}% MAPE {res[n]['mape']:5.2f}% RMSE {res[n]['rmse']:>9,.0f} | chain WAPE {chain[n]['wape']}%")
T[["store", "date", "sales", "naive", "holt_winters", "ridge", "xgboost", "ensemble", "is_hol"]].rename(columns={"sales": "actual"}).round(0).to_csv("outputs/backtest.csv", index=False)
per_store = T.groupby("store").apply(lambda g: float(np.abs(g.sales - g.ensemble).sum() / g.sales.sum() * 100)).round(2).to_dict()
hol_err = {"holiday weeks": metrics(T[T.is_hol == 1].sales, T[T.is_hol == 1].ensemble)["wape"] if (T.is_hol == 1).any() else None, "normal weeks": metrics(T[T.is_hol == 0].sales, T[T.is_hol == 0].ensemble)["wape"]}
rel = (T.sales / T.ensemble - 1); q10, q90 = float(rel.quantile(.1)), float(rel.quantile(.9))
imp = sorted(zip(FEATS, xgb.feature_importances_.round(4).tolist()), key=lambda t: -t[1])

# ---------- 2. final model -> next 26 weeks ----------
xgb2, _, base2 = fit_models(last)
Fut = F[F.date > last].copy(); Xf, bf = feats(Fut, base2); Fut["xgboost"] = xgb2.predict(Xf[FEATS]) * bf; fut_dates = list(full[full > last]); hw2 = {}
for s_ in stores:
    y_ = P.loc[P.index <= last, s_].dropna().values
    try: hw2[s_] = ExponentialSmoothing(y_, trend="add", damped_trend=True, seasonal="mul", seasonal_periods=52, initialization_method="estimated").fit().forecast(H)
    except Exception: hw2[s_] = Fut[Fut.store == s_].sort_values("date").xgboost.values
Fut["holt_winters"] = [hw2[s_][fut_dates.index(d)] for s_, d in zip(Fut.store, Fut.date)]; Fut["forecast"] = (Fut.xgboost + Fut.holt_winters) / 2
Fut["lo"] = Fut.forecast * (1 + q10); Fut["hi"] = Fut.forecast * (1 + q90)
Fut[["store", "date", "forecast", "lo", "hi", "is_hol"]].round(0).to_csv("outputs/future.csv", index=False)

# ---------- 3. history + holiday uplift ----------
H_ = F[F.sales.notna()].copy(); H_["ratio"] = H_.sales / H_.store.map(H_.groupby("store").sales.mean())
H_[["store", "date", "sales", "type", "size", "sb", "ld", "tg", "xm", "is_hol"]].assign(size=lambda d: (d["size"] * 1e5).astype(int)).round(0).to_csv("outputs/weekly_store.csv", index=False)
uplift = {n: round(float(H_[H_[k] == 1].ratio.mean() / H_[H_.is_hol == 0].ratio.mean() - 1) * 100, 1) for k, n in [("sb", "Super Bowl"), ("ld", "Labor Day"), ("tg", "Thanksgiving"), ("xm", "Christmas week")]}
json.dump(dict(models=res, chain=chain, per_store_wape=per_store, hol_err=hol_err, interval=[q10, q90], importance=imp, uplift=uplift, horizon=H, n_rows=len(raw), n_stores=len(stores),
               start=str(P.index.min().date()), last=str(last.date()), test_start=str(test_dates[0].date()), train_end=str(train_end.date()), fut_end=str(full[-1].date())), open("outputs/metrics.json", "w"))
print("holiday vs normal WAPE:", hol_err, "| uplift:", uplift); print("future total next 26w: $%.1fM" % (Fut.forecast.sum() / 1e6))
