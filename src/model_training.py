import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')
import os

def load_processed_data(ticker):
    """Load processed data for a specific ticker"""
    file_path = f"data/processed/{ticker}_processed.csv"
    df = pd.read_csv(file_path, parse_dates=['Date'], index_col='Date')
    return df

def prepare_features_target(df):
    """Prepare features and target variable"""
    # Exclude non-feature columns
    exclude_cols = ['Target', 'Date', 'Open', 'High', 'Low', 'Close', 'Volume', 
                   'Dividends', 'Stock Splits', 'Capital Gains']
    
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    X = df[feature_cols]
    y = df['Target']
    
    return X, y, feature_cols

def train_models(X, y, ticker):
    """Train multiple models and evaluate performance"""
    # Time-series split for validation
    tscv = TimeSeriesSplit(n_splits=5)
    
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
        'XGBoost': xgb.XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss')
    }
    
    results = {}
    feature_importances = {}
    
    print(f"\nTraining models for {ticker}")
    print("=" * 50)
    
    for model_name, model in models.items():
        print(f"\nTraining {model_name}...")
        
        accuracies = []
        precisions = []
        recalls = []
        
        # Time-series cross-validation
        for train_index, test_index in tscv.split(X):
            X_train, X_test = X.iloc[train_index], X.iloc[test_index]
            y_train, y_test = y.iloc[train_index], y.iloc[test_index]
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Train model
            model.fit(X_train_scaled, y_train)
            
            # Predict
            y_pred = model.predict(X_test_scaled)
            
            # Calculate metrics
            accuracies.append(accuracy_score(y_test, y_pred))
            precisions.append(precision_score(y_test, y_pred, zero_division=0))
            recalls.append(recall_score(y_test, y_pred, zero_division=0))
        
        # Store results
        results[model_name] = {
            'accuracy': np.mean(accuracies),
            'precision': np.mean(precisions),
            'recall': np.mean(recalls),
            'f1_score': 2 * (np.mean(precisions) * np.mean(recalls)) / (np.mean(precisions) + np.mean(recalls) + 1e-10)
        }
        
        # Store feature importances for tree-based models
        if hasattr(model, 'feature_importances_'):
            feature_importances[model_name] = model.feature_importances_
        
        print(f"  Accuracy: {results[model_name]['accuracy']:.3f}")
        print(f"  Precision: {results[model_name]['precision']:.3f}")
        print(f"  Recall: {results[model_name]['recall']:.3f}")
        print(f"  F1-Score: {results[model_name]['f1_score']:.3f}")
    
    return results, feature_importances

def analyze_feature_importances(feature_importances, feature_cols, ticker):
    """Analyze and display feature importances"""
    print(f"\nFeature Importances for {ticker}:")
    print("=" * 50)
    
    for model_name, importances in feature_importances.items():
        print(f"\n{model_name}:")
        # Create DataFrame of feature importances
        feat_imp_df = pd.DataFrame({
            'feature': feature_cols,
            'importance': importances
        })
        feat_imp_df = feat_imp_df.sort_values('importance', ascending=False)
        
        # Display top 10 features
        print("Top 10 features:")
        for i, (feature, importance) in enumerate(zip(feat_imp_df['feature'][:10], feat_imp_df['importance'][:10])):
            print(f"  {i+1}. {feature}: {importance:.4f}")

def compare_baseline_accuracy(df, ticker):
    """Compare model accuracy against baseline (always predict up)"""
    baseline_accuracy = df['Target'].mean()
    print(f"\nBaseline Accuracy (always predict up): {baseline_accuracy:.3f}")
    return baseline_accuracy

def train_all_stocks():
    """Train models for all stocks"""
    tickers = ["AAPL", "MSFT", "GOOGL", "SPY"]
    all_results = {}
    
    for ticker in tickers:
        print(f"\n{'='*60}")
        print(f"TRAINING MODELS FOR {ticker}")
        print(f"{'='*60}")
        
        try:
            # Load processed data
            df = load_processed_data(ticker)
            
            # Prepare features and target
            X, y, feature_cols = prepare_features_target(df)
            
            # Compare against baseline
            baseline_acc = compare_baseline_accuracy(df, ticker)
            
            # Train models
            results, feature_importances = train_models(X, y, ticker)
            
            # Analyze feature importances
            if feature_importances:
                analyze_feature_importances(feature_importances, feature_cols, ticker)
            
            # Store results
            all_results[ticker] = {
                'baseline_accuracy': baseline_acc,
                'model_results': results
            }
            
        except Exception as e:
            print(f"Error training models for {ticker}: {e}")
        
        print(f"{'='*60}")
    
    return all_results

def save_results(results):
    """Save model results to CSV"""
    results_df = pd.DataFrame()
    
    for ticker, ticker_results in results.items():
        baseline = ticker_results['baseline_accuracy']
        for model_name, metrics in ticker_results['model_results'].items():
            results_df = pd.concat([results_df, pd.DataFrame({
                'Ticker': [ticker],
                'Model': [model_name],
                'Baseline_Accuracy': [baseline],
                'Accuracy': [metrics['accuracy']],
                'Precision': [metrics['precision']],
                'Recall': [metrics['recall']],
                'F1_Score': [metrics['f1_score']],
                'Improvement_over_Baseline': [metrics['accuracy'] - baseline]
            })])
    
    os.makedirs("models", exist_ok=True)
    results_df.to_csv("models/model_results.csv", index=False)
    print("\nResults saved to models/model_results.csv")
    
    return results_df

if __name__ == "__main__":
    print("Starting model training...")
    results = train_all_stocks()
    results_df = save_results(results)
    
    print("\nFinal Results Summary:")
    print("=" * 60)
    print(results_df[['Ticker', 'Model', 'Accuracy', 'Improvement_over_Baseline']].to_string(index=False))