"""Downloads the real Walmart Store Sales dataset (Kaggle 'Walmart Recruiting - Store Sales Forecasting', cleaned & merged:
420,212 weekly store-department records, 45 stores, 99 departments, Feb 2010 - Oct 2012)."""
import os, urllib.request
os.makedirs("data", exist_ok=True)
url = "https://raw.githubusercontent.com/ezgigm/Project4_Store_Sales_Forecasting/master/clean_data.csv"
print("Downloading (~60 MB)..."); urllib.request.urlretrieve(url, "data/walmart.csv"); print("Saved data/walmart.csv")
