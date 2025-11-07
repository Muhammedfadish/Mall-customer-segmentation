import pandas as pd

# ✅ Step 1: Read your large CSV file
# Replace with your file name (in the same folder as this script)
input_path = "D:\Machine Learning(ML)\KNN Alghorithm\healthcare_dataset.csv"

print("📂 Loading dataset... (this may take a few seconds)")
df = pd.read_csv(input_path)
print(f"✅ Original dataset shape: {df.shape}")

# ✅ Step 2: Drop duplicates and rows with missing values (optional but recommended)
df = df.drop_duplicates()
df = df.dropna()
print(f"🧹 Cleaned dataset shape: {df.shape}")

# ✅ Step 3: Randomly sample 10,000 rows
df_small = df.sample(n=10000, random_state=42)
print(f"✅ Reduced dataset shape: {df_small.shape}")

# ✅ Step 4: Save reduced dataset
output_path = "healthcare_dataset_10k.csv"
df_small.to_csv(output_path, index=False)
print(f"💾 Saved reduced file as: {output_path}")
