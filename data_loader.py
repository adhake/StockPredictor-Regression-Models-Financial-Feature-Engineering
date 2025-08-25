import yfinance as yf 

def load(ticker, start, end): # download financial data for given ticker, start and end date
    df = yf.download(ticker, start, end)
    return df