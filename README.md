# DemandIQ: Retail Demand Forecasting on Real Walmart Data
Dataset: Walmart Store Sales (Kaggle "Walmart Recruiting - Store Sales Forecasting"), 420,212 store-department weekly records,
45 stores, Feb 2010 - Oct 2012.

**Pipeline:** store-week aggregation -> seasonal lag features (last-year same week, holiday flags) -> 5 forecasters compared on a
26-week time-based hold-out (Seasonal Naive, Holt-Winters, Ridge, XGBoost, Ensemble) -> best model refit on all history ->
26-week future forecast with empirical prediction intervals -> Streamlit dashboard with inventory-planning simulator.

## Run in VS Code
```
pip install -r requirements.txt
python download_data.py     # ~60 MB; only needed to re-run the pipeline
python pipeline.py          # prints your metrics, rewrites outputs/
streamlit run app.py        # works immediately: outputs/ is included
```

## Resume bullet (use the numbers pipeline.py prints on your machine)
Built a retail demand-forecasting system on 420K Walmart records (Python, statsmodels, XGBoost, Streamlit): compared 5 forecasting
models on a 26-week time-based hold-out, reaching 3.8% store-level WAPE (27% lower error than a seasonal-naive baseline) and 1.9%
chain-level WAPE with an ensemble of Holt-Winters and XGBoost; added a 26-week forecast with prediction intervals and an
inventory safety-stock simulator.
