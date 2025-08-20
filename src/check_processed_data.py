import pandas as pd
import os

def check_processed_data():
    """Check the processed data files"""
    data_dir = "data/processed"
    files = os.listdir(data_dir)
    
    print("Processed files and their features:")
    for file in files:
        if file.endswith('.csv'):
            file_path = os.path.join(data_dir, file)
            df = pd.read_csv(file_path)
            print(f"\n{file}:")
            print(f"  - Shape: {df.shape}")
            print(f"  - Columns: {list(df.columns)}")
            print(f"  - Target variable distribution:")
            if 'Target' in df.columns:
                target_counts = df['Target'].value_counts()
                print(f"      Up days (1): {target_counts.get(1, 0)}")
                print(f"      Down days (0): {target_counts.get(0, 0)}")
                print(f"      Accuracy if always up: {target_counts.get(1, 0)/len(df):.2%}")

if __name__ == "__main__":
    check_processed_data()