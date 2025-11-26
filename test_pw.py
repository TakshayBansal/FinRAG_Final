import yfinance as yf

df = yf.download("HEROMOTOCO.NS", start="2023-01-01", end="2023-06-30")
print(df.head())