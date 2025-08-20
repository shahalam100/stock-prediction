import yfinance as yf
import pandas as pd
import os
from datetime import datetime, timedelta

def download_stock_data(ticker, period="5y"):
    """
    Download historical stock data for a given ticker
    """
    stock = yf.Ticker(ticker)
    df = stock.history(period=period)
    return df

def save_data(df, filename):
    """
    Save DataFrame to CSV
    """
    # Create directories if they don't exist
    os.makedirs("data/raw", exist_ok=True)
    df.to_csv(f"data/raw/{filename}.csv")

if __name__ == "__main__":
    # Create necessary directories
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    
    # Example: Download Apple stock data
    tickers = ["AAPL", "MSFT", "GOOGL", "SPY"]  # Add more as needed
    
    for ticker in tickers:
        print(f"Downloading data for {ticker}")
        data = download_stock_data(ticker)
        save_data(data, f"{ticker}_historical")
        print(f"Saved data for {ticker}")
    
    print("Data collection completed successfully!")