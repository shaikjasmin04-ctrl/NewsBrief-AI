
import pandas as pd

# Load the downloaded dataset
df = pd.read_csv("news_sample.csv")

print("Dataset loaded successfully!")
print("Number of rows and columns:", df.shape)
print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst article title/content:")
print(df["article"].iloc[0][:500])

print("\nReference summary:")
print(df["highlights"].iloc[0])

print("\nMissing values:")
print(df.isnull().sum())
