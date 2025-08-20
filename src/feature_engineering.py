import pandas as pd
import numpy as np
from ta import momentum, volatility, trend, volume
import os

def load_stock_data(ticker):
    """Load and prepare stock data"""
    file_path = f"data/raw/{ticker}_historical.csv"
    df = pd.read_csv(file_path, parse_dates=['Date'], index_col='Date')
    df.sort_index(inplace=True)
    return df

def calculate_technical_indicators(df):
    """Calculate various technical indicators using ta package"""
    # Ensure we have enough data for calculations
    if len(df) < 50:
        print("Not enough data for technical indicators")
        return df
    
    # Price-based features
    df['Price_Change'] = df['Close'].pct_change()
    df['High_Low_Spread'] = (df['High'] - df['Low']) / df['Close']
    df['Open_Close_Spread'] = (df['Close'] - df['Open']) / df['Open']
    
    # Moving averages
    df['MA_7'] = df['Close'].rolling(window=7).mean()
    df['MA_21'] = df['Close'].rolling(window=21).mean()
    df['MA_50'] = df['Close'].rolling(window=50).mean()
    df['MA_200'] = df['Close'].rolling(window=200).mean()
    
    # Moving average ratios
    df['MA_7_21_Ratio'] = df['MA_7'] / df['MA_21']
    df['MA_21_50_Ratio'] = df['MA_21'] / df['MA_50']
    df['Price_MA50_Ratio'] = df['Close'] / df['MA_50']
    
    # Volatility indicators
    df['Volatility_7'] = df['Close'].rolling(window=7).std()
    df['Volatility_21'] = df['Close'].rolling(window=21).std()
    df['Volume_MA_7'] = df['Volume'].rolling(window=7).mean()
    df['Volume_MA_21'] = df['Volume'].rolling(window=21).mean()
    
    # RSI using ta package
    df['RSI_14'] = momentum.rsi(df['Close'], window=14)
    
    # MACD using ta package
    macd_indicator = trend.MACD(df['Close'])
    df['MACD'] = macd_indicator.macd()
    df['MACD_Signal'] = macd_indicator.macd_signal()
    df['MACD_Hist'] = macd_indicator.macd_diff()
    
    # Bollinger Bands using ta package
    bb_indicator = volatility.BollingerBands(df['Close'])
    df['BB_Upper'] = bb_indicator.bollinger_hband()
    df['BB_Middle'] = bb_indicator.bollinger_mavg()
    df['BB_Lower'] = bb_indicator.bollinger_lband()
    df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / df['BB_Middle']
    
    # Stochastic Oscillator using ta package
    stoch_indicator = momentum.StochasticOscillator(df['High'], df['Low'], df['Close'])
    df['Stoch_K'] = stoch_indicator.stoch()
    df['Stoch_D'] = stoch_indicator.stoch_signal()
    
    # On-Balance Volume
    df['OBV'] = volume.on_balance_volume(df['Close'], df['Volume'])
    
    # Average True Range (ATR)
    atr_indicator = volatility.AverageTrueRange(df['High'], df['Low'], df['Close'])
    df['ATR'] = atr_indicator.average_true_range()
    
    # Target variable: Next day's price change (1 = up, 0 = down)
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    
    # Drop rows with missing values (from indicator calculations)
    df.dropna(inplace=True)
    
    return df

def save_processed_data(df, ticker):
    """Save processed data with features"""
    os.makedirs("data/processed", exist_ok=True)
    df.to_csv(f"data/processed/{ticker}_processed.csv")
    print(f"Saved processed data for {ticker} with {df.shape[1]} features")

def process_all_stocks():
    """Process all stock data"""
    tickers = ["AAPL", "MSFT", "GOOGL", "SPY"]
    
    for ticker in tickers:
        print(f"Processing {ticker}...")
        try:
            # Load raw data
            df = load_stock_data(ticker)
            
            # Calculate technical indicators
            df_processed = calculate_technical_indicators(df)
            
            # Save processed data
            save_processed_data(df_processed, ticker)
            
            print(f"  Original shape: {df.shape}")
            print(f"  Processed shape: {df_processed.shape}")
            print(f"  Features added: {df_processed.shape[1] - df.shape[1]}")
            
        except Exception as e:
            print(f"Error processing {ticker}: {e}")
        
        print("-" * 50)

if __name__ == "__main__":
    print("Starting feature engineering...")
    process_all_stocks()
    print("Feature engineering completed!")