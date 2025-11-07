# ✅ STEP 1: Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import os

# ============================================================
# ✅ STEP 2: Auto-create folder for saving plots
# ============================================================

# Get current directory (where script is running)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOT_DIR = os.path.join(BASE_DIR, "plots")

# Create "plots" folder automatically if not exists
os.makedirs(PLOT_DIR, exist_ok=True)

print(f"📂 Plot folder created at: {PLOT_DIR}")

# ============================================================
# ✅ STEP 3: Load Dataset
# ============================================================

# Make sure you have Mall_Customers.csv in the same directory
data_path = os.path.join(BASE_DIR, "Data", "Mall_Customers.csv")

# Read dataset
data = pd.read_csv("D:\Machine Learning(ML)\K-means Cluster\Mall customer segmentation\Data\Mall_Customers.csv")
print("\n✅ Dataset Loaded Successfully!")
print(data.head())

# ============================================================
# ✅ STEP 4: Explore Data
# ============================================================

print("\n📊 Dataset Info:")
print(data.info())

print("\n🧮 Basic Statistics:")
print(data.describe())

print("\n🔍 Missing Values:")
print(data.isnull().sum())

# ============================================================
# ✅ STEP 5: Select Features for Clustering
# ============================================================

# We'll use Annual Income and Spending Score for simplicity
X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

print("\n✅ Selected Features for Clustering:")
print(X.head())

# ============================================================
# ✅ STEP 6: Feature Scaling
# ============================================================

# Standardize the data for better performance
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n📏 Data Scaled Successfully!")
print(X_scaled[:5])

# ============================================================
# ✅ STEP 7: Find Optimal K using Elbow Method
# ============================================================

wcss = []  # Within-Cluster Sum of Squares
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# Plot elbow graph
plt.figure(figsize=(8,5))
plt.plot(range(1, 11), wcss, marker='o', color='purple')
plt.title('Elbow Method - Optimal K')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('WCSS')	
plt.grid(True)

# Save elbow plot automatically
elbow_path = os.path.join(PLOT_DIR, "elbow_plot.png")
plt.savefig(elbow_path)
plt.show()
print(f"📊 Elbow plot saved at: {elbow_path}")

# Based on elbow curve, usually k=5 is optimal
k = 5

# ============================================================
# ✅ STEP 8: Train K-Means Model
# ============================================================

kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42)
clusters = kmeans.fit_predict(X_scaled)

# Add cluster labels to original data
data['Cluster'] = clusters

print("\n✅ K-Means Model Trained Successfully!")
print(data.head())

# ============================================================
# ✅ STEP 9: Visualize Clusters
# ============================================================

plt.figure(figsize=(8,6))
sns.scatterplot(
    x=X_scaled[:,0],
    y=X_scaled[:,1],
    hue=clusters,
    palette='Set2',
    s=100,
    edgecolor='black'
)
plt.title('Customer Segments (K-Means Clustering)')
plt.xlabel('Annual Income (scaled)')
plt.ylabel('Spending Score (scaled)')
plt.legend(title='Cluster')
plt.grid(True)

# Save cluster visualization automatically
cluster_plot_path = os.path.join(PLOT_DIR, "cluster_plot.png")
plt.savefig(cluster_plot_path)
plt.show()

print(f"🌸 Cluster plot saved at: {cluster_plot_path}")

# ============================================================
# ✅ STEP 10: Analyze Cluster Results
# ============================================================

cluster_summary = data.groupby('Cluster')[['Annual Income (k$)', 'Spending Score (1-100)']].mean()
print("\n📈 Cluster Summary (Mean Values):")
print(cluster_summary)

print("""
🧠 Example Interpretation:
- Cluster 0: Low income, low spending (Budget Shoppers)
- Cluster 1: High income, high spending (Luxury Shoppers)
- Cluster 2: Moderate income, moderate spending (Average Customers)
- Cluster 3: High income, low spending (Careful Spenders)
- Cluster 4: Low income, high spending (Impulsive Buyers)
""")

# ============================================================
# ✅ STEP 11: Save Results
# ============================================================

output_path = os.path.join(BASE_DIR, "mall_customers_clustered.csv")
data.to_csv(output_path, index=False)
print(f"💾 Clustered dataset saved at: {output_path}")
