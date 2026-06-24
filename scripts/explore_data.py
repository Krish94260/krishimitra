# explore_data.py — to be implemented
import pandas as pd

df = pd.read_csv('/Users/krishdhamecha/Documents/Project/merge_kcc/NodalOfficer_Details.csv')

print("Total rows:", len(df))
print("\nColumns:", list(df.columns))
print("\nFirst 3 rows:")
print(df.head(3).to_string())
print("\nMissing values per column:")
print(df.isnull().sum())