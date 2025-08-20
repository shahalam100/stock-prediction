import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from datetime import datetime, timedelta
import ta
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Stock Prediction Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        margin: 0.5rem;
    }
    .prediction-up {
        color: green;
        font-weight: bold;
    }
    .prediction-down {
        color: red;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">📊 Stock Prediction Dashboard</h1>', unsafe_allow_html=True)

# Sidebar
st.sidebar.title("Configuration")
ticker = st.sidebar.selectbox(
    "Select Stock:",
    ["AAPL", "MSFT", "GOOGL", "GOOG", "TSLA", "NVDA", "AMZN", "SPY", "QQQ"]
)

period = st.sidebar.selectbox(
    "Select Period:",
    ["1mo", "3mo", "6mo", "1y", "2y", "5y"],
    index=3
)

# Main function
def main():
    # Load data
    @st.cache_data
    def load_data(ticker, period):
        stock = yf.Ticker(ticker)
        df = stock.history(period=period)
        return df

    # Calculate technical indicators
    def calculate_indicators(df):
        # Moving averages
        df['MA_20'] = df['Close'].rolling(window=20).mean()
        df['MA_50'] = df['Close'].rolling(window=50).mean()
        
        # RSI
        df['RSI'] = ta.momentum.rsi(df['Close'], window=14)
        
        # MACD
        macd = ta.trend.MACD(df['Close'])
        df['MACD'] = macd.macd()
        df['MACD_Signal'] = macd.macd_signal()
        df['MACD_Hist'] = macd.macd_diff()
        
        # Bollinger Bands
        bb = ta.volatility.BollingerBands(df['Close'])
        df['BB_Upper'] = bb.bollinger_hband()
        df['BB_Lower'] = bb.bollinger_lband()
        
        # Stochastic
        stoch = ta.momentum.StochasticOscillator(df['High'], df['Low'], df['Close'])
        df['Stoch_K'] = stoch.stoch()
        df['Stoch_D'] = stoch.stoch_signal()
        
        return df

    # Train prediction model
    def train_model(df):
        # Create features
        df['Price_Change'] = df['Close'].pct_change()
        df['Volume_Change'] = df['Volume'].pct_change()
        df['MA_20_50_Ratio'] = df['MA_20'] / df['MA_50']
        
        # Target: next day price change direction
        df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
        
        # Feature columns
        feature_cols = ['RSI', 'MACD', 'MACD_Hist', 'Stoch_K', 'Stoch_D', 
                       'Price_Change', 'Volume_Change', 'MA_20_50_Ratio']
        
        # Drop NaN values
        df_clean = df.dropna()
        
        if len(df_clean) < 50:
            return None, None, None
        
        X = df_clean[feature_cols]
        y = df_clean['Target']
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train Random Forest
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_scaled, y)
        
        return model, scaler, feature_cols

    # Make prediction
    def make_prediction(model, scaler, feature_cols, df):
        latest_data = df.iloc[-1][feature_cols].values.reshape(1, -1)
        latest_scaled = scaler.transform(latest_data)
        prediction = model.predict(latest_scaled)[0]
        probability = model.predict_proba(latest_scaled)[0]
        
        return prediction, probability

    # Load and process data
    df = load_data(ticker, period)
    df = calculate_indicators(df)
    
    # Display basic info
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Current Price", f"${df['Close'].iloc[-1]:.2f}")
    with col2:
        change = df['Close'].iloc[-1] - df['Close'].iloc[-2]
        st.metric("Daily Change", f"${change:.2f}", f"{change/df['Close'].iloc[-2]*100:.2f}%")
    with col3:
        st.metric("RSI", f"{df['RSI'].iloc[-1]:.1f}")
    with col4:
        st.metric("Volume", f"{df['Volume'].iloc[-1]:,}")

    # Main tabs
    tab1, tab2, tab3, tab4 = st.tabs(["Price Chart", "Technical Analysis", "Prediction", "Historical Performance"])

    with tab1:
        # Price chart with moving averages
        fig = make_subplots(rows=2, cols=1, 
                           subplot_titles=('Price with Moving Averages', 'Volume'),
                           vertical_spacing=0.1,
                           row_width=[0.7, 0.3])
        
        # Price data
        fig.add_trace(go.Candlestick(x=df.index,
                                    open=df['Open'],
                                    high=df['High'],
                                    low=df['Low'],
                                    close=df['Close'],
                                    name='Price'), row=1, col=1)
        
        # Moving averages
        fig.add_trace(go.Scatter(x=df.index, y=df['MA_20'], 
                               name='20-Day MA', line=dict(color='orange')), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['MA_50'], 
                               name='50-Day MA', line=dict(color='red')), row=1, col=1)
        
        # Volume
        fig.add_trace(go.Bar(x=df.index, y=df['Volume'], 
                           name='Volume', marker_color='lightblue'), row=2, col=1)
        
        fig.update_layout(height=600, showlegend=True)
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        # Technical indicators
        col1, col2 = st.columns(2)
        
        with col1:
            # RSI chart
            fig_rsi = go.Figure()
            fig_rsi.add_trace(go.Scatter(x=df.index, y=df['RSI'], name='RSI'))
            fig_rsi.add_hline(y=70, line_dash="dash", line_color="red")
            fig_rsi.add_hline(y=30, line_dash="dash", line_color="green")
            fig_rsi.update_layout(title="RSI (14 periods)", height=300)
            st.plotly_chart(fig_rsi, use_container_width=True)
            
            # Stochastic
            fig_stoch = go.Figure()
            fig_stoch.add_trace(go.Scatter(x=df.index, y=df['Stoch_K'], name='Stochastic %K'))
            fig_stoch.add_trace(go.Scatter(x=df.index, y=df['Stoch_D'], name='Stochastic %D'))
            fig_stoch.update_layout(title="Stochastic Oscillator", height=300)
            st.plotly_chart(fig_stoch, use_container_width=True)
        
        with col2:
            # MACD
            fig_macd = go.Figure()
            fig_macd.add_trace(go.Scatter(x=df.index, y=df['MACD'], name='MACD'))
            fig_macd.add_trace(go.Scatter(x=df.index, y=df['MACD_Signal'], name='Signal'))
            fig_macd.add_trace(go.Bar(x=df.index, y=df['MACD_Hist'], name='Histogram'))
            fig_macd.update_layout(title="MACD", height=300)
            st.plotly_chart(fig_macd, use_container_width=True)
            
            # Bollinger Bands
            fig_bb = go.Figure()
            fig_bb.add_trace(go.Scatter(x=df.index, y=df['BB_Upper'], name='Upper Band'))
            fig_bb.add_trace(go.Scatter(x=df.index, y=df['Close'], name='Price', line=dict(color='blue')))
            fig_bb.add_trace(go.Scatter(x=df.index, y=df['BB_Lower'], name='Lower Band'))
            fig_bb.update_layout(title="Bollinger Bands", height=300)
            st.plotly_chart(fig_bb, use_container_width=True)

    with tab3:
        # Prediction section
        st.header("📈 Next Day Prediction")
        
        # Train model and make prediction
        model, scaler, feature_cols = train_model(df)
        
        if model is not None:
            prediction, probability = make_prediction(model, scaler, feature_cols, df)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Prediction Result")
                if prediction == 1:
                    st.markdown(f'<h2 class="prediction-up">📈 PRICE WILL GO UP</h2>', unsafe_allow_html=True)
                    st.metric("Confidence", f"{probability[1]*100:.1f}%")
                else:
                    st.markdown(f'<h2 class="prediction-down">📉 PRICE WILL GO DOWN</h2>', unsafe_allow_html=True)
                    st.metric("Confidence", f"{probability[0]*100:.1f}%")
            
            with col2:
                st.subheader("Probability Distribution")
                fig_prob = go.Figure(go.Bar(
                    x=['Down', 'Up'],
                    y=[probability[0]*100, probability[1]*100],
                    marker_color=['red', 'green']
                ))
                fig_prob.update_layout(title="Prediction Probabilities", 
                                     yaxis_title="Probability (%)",
                                     height=300)
                st.plotly_chart(fig_prob, use_container_width=True)
            
            # Feature importance
            st.subheader("Feature Importance")
            feature_importance = pd.DataFrame({
                'Feature': feature_cols,
                'Importance': model.feature_importances_
            }).sort_values('Importance', ascending=True)
            
            fig_importance = go.Figure(go.Bar(
                x=feature_importance['Importance'],
                y=feature_importance['Feature'],
                orientation='h'
            ))
            fig_importance.update_layout(title="Feature Importance for Prediction", height=400)
            st.plotly_chart(fig_importance, use_container_width=True)
            
        else:
            st.warning("Not enough data to make a prediction. Please select a longer time period.")

    with tab4:
        # Historical performance analysis
        st.header("📊 Historical Performance Analysis")
        
        # Calculate daily returns
        df['Daily_Return'] = df['Close'].pct_change()
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Returns distribution
            fig_returns = px.histogram(df, x='Daily_Return', nbins=50, 
                                     title="Distribution of Daily Returns")
            st.plotly_chart(fig_returns, use_container_width=True)
        
        with col2:
            # Cumulative returns
            df['Cumulative_Return'] = (1 + df['Daily_Return']).cumprod()
            fig_cumulative = px.line(df, x=df.index, y='Cumulative_Return',
                                   title="Cumulative Returns")
            st.plotly_chart(fig_cumulative, use_container_width=True)
        
        # Performance metrics
        st.subheader("Performance Metrics")
        metrics_df = pd.DataFrame({
            'Metric': ['Average Daily Return', 'Volatility', 'Sharpe Ratio', 
                      'Best Day', 'Worst Day', 'Positive Days'],
            'Value': [
                f"{df['Daily_Return'].mean()*100:.2f}%",
                f"{df['Daily_Return'].std()*100:.2f}%",
                f"{df['Daily_Return'].mean()/df['Daily_Return'].std():.2f}",
                f"{df['Daily_Return'].max()*100:.2f}%",
                f"{df['Daily_Return'].min()*100:.2f}%",
                f"{(df['Daily_Return'] > 0).sum()/len(df)*100:.1f}%"
            ]
        })
        st.dataframe(metrics_df, use_container_width=True)

# Run the app
if __name__ == "__main__":
    main()