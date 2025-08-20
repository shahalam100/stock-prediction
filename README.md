# Stock Prediction Dashboard ?? 
 
A comprehensive stock market prediction system with machine learning and real-time web dashboard. 
 
## Features 
 
- ?? Real-time stock data from Yahoo Finance 
- ?? Multiple ML models (Random Forest, XGBoost, LSTM) 
- ?? Technical indicators (RSI, MACD, Bollinger Bands) 
- ?? Interactive Streamlit web dashboard 
- ?? Historical accuracy analysis 
- ?? Next-day price prediction 
 
## Installation 
 
\`\`\`bash 
pip install -r requirements.txt 
\`\`\` 
 
## Usage 
 
\`\`\`bash 
# Run data collection 
python src/data_collection.py 
 
# Run feature engineering  
python src/feature_engineering.py 
 
# Run model training 
python src/model_training.py 
 
# Launch web dashboard 
streamlit run app.py 
\`\`\` 
 
## Project Structure 
 
\`\`\` 
stock-prediction/ 
ÃÄÄ data/           # Raw and processed data 
ÃÄÄ models/         # Trained models 
ÃÄÄ notebooks/      # Analysis notebooks 
ÃÄÄ src/           # Source code 
ÃÄÄ app.py         # Web application 
ÀÄÄ requirements.txt 
\`\`\` 
