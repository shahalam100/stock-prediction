import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def load_stock_data(ticker):
    """Load data for a specific ticker"""
    file_path = f"data/raw/{ticker}_historical.csv"
    df = pd.read_csv(file_path, parse_dates=['Date'], index_col='Date')
    return df

def basic_analysis(ticker):
    """Perform basic analysis on a stock"""
    print(f"Analyzing {ticker} data...")
    df = load_stock_data(ticker)
    
    print(f"\nBasic Information for {ticker}:")
    print(f"Data shape: {df.shape}")
    print(f"Date range: {df.index.min()} to {df.index.max()}")
    
    print("\nFirst 5 rows:")
    print(df.head())
    
    print("\nDescriptive statistics:")
    print(df.describe())
    
    # Calculate daily returns
    df['Daily_Return'] = df['Close'].pct_change()
    
    # Plot closing prices
    plt.figure(figsize=(12, 6))
    plt.plot(df.index, df['Close'])
    plt.title(f'{ticker} Closing Prices')
    plt.xlabel('Date')
    plt.ylabel('Price ($)')
    plt.grid(True)
    plt.savefig(f'notebooks/{ticker}_closing_prices.png')
    plt.close()
    
    # Plot daily returns
    plt.figure(figsize=(12, 6))
    plt.plot(df.index, df['Daily_Return'])
    plt.title(f'{ticker} Daily Returns')
    plt.xlabel('Date')
    plt.ylabel('Daily Return')
    plt.grid(True)
    plt.savefig(f'notebooks/{ticker}_daily_returns.png')
    plt.close()
    
    return df

if __name__ == "__main__":
    # Create notebooks directory if it doesn't exist
    os.makedirs("notebooks", exist_ok=True)
    
    # Analyze each stock
    tickers = ["AAPL", "MSFT", "GOOGL", "SPY"]
    
    for ticker in tickers:
        try:
            basic_analysis(ticker)
            print(f"Completed analysis for {ticker}")
            print("-" * 50)
        except Exception as e:
            print(f"Error analyzing {ticker}: {e}")