from data_loader import load
from preprocessing import *
from models import *
from datetime import date
from dateutil.relativedelta import relativedelta
import yfinance as yf

today = date.today() # today's date
end_date = today.strftime('%Y-%m-%d')

start = (today - relativedelta(months=6)).strftime('%Y-%m-%d')  # get start date for historical data


def get_valid_ticker(): # keep prompting user to enter a valid ticker
    while True:
        ticker_input = input("Enter a stock ticker (e.g., AAPL, MSFT, TSLA): ").upper()
        ticker = yf.Ticker(ticker_input)
        
        try:
            hist = ticker.history(period="1d")
            if not hist.empty:
                print(f"Valid ticker: {ticker_input}")
                return ticker_input
            else:
                print("Invalid ticker or no data found. Try again.")
        except Exception as e:
            print(f"Error fetching ticker: {e}")
            print("Try again.")

ticker = get_valid_ticker()

lin_model, lin_pred = lin_reg(ticker, start, end_date)
poly_model, poly_pred = poly_reg(ticker, start, end_date)
tree_model, tree_pred = tree_reg(ticker, start, end_date)