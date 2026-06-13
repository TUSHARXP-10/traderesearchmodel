
import requests

symbol = "BNBUSDT"
interval = "5m"
limit = 10

url = "https://fapi.binance.com/futures/data/openInterestHist"
params = {"symbol": symbol, "period": interval, "limit": limit}

response = requests.get(url, params=params, timeout=15)
response.raise_for_status()
data = response.json()
print("Response data:", data)
if data:
    print("First item keys:", data[0].keys())
