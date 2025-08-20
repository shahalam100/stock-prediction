import pandas as pd
import os

def check_data_files():
    """Check the downloaded data files"""
    data_dir = "data/raw"
    files = os.listdir(data_dir)
    
    print("Downloaded files:")
    for file in files:
        if file.endswith('.csv'):
            file_path = os.path.join(data_dir, file)
            df = pd.read_csv(file_path)
            print(f"\n{file}:")
            print(f"  - Shape: {df.shape}")
            print(f"  - Date range: {df.iloc[0]['Date']} to {df.iloc[-1]['Date']}")
            print(f"  - Columns: {list(df.columns)}")

if __name__ == "__main__":
    check_data_files()