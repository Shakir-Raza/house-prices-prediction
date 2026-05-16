import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

train = pd.read_csv('train.csv')

# ── 1. SalePrice Distribution ──────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(train['SalePrice'], bins=50, color='steelblue', edgecolor='white')
axes[0].set_title('SalePrice Distribution (Original)')
axes[0].set_xlabel('SalePrice')

axes[1].hist(np.log1p(train['SalePrice']), bins=50, color='coral', edgecolor='white')
axes[1].set_title('SalePrice Distribution (Log Transformed)')
axes[1].set_xlabel('log(SalePrice)')

plt.tight_layout()
plt.savefig('plot1_saleprice_distribution.png', dpi=150)
plt.show()
print("Plot 1 saved!")

# ── 2. Missing Values ──────────────────────────────────────
missing = train.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)

plt.figure(figsize=(14, 6))
missing.plot(kind='bar', color='tomato', edgecolor='white')
plt.title('Missing Values per Column')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('plot2_missing_values.png', dpi=150)
plt.show()
print("Plot 2 saved!")
print("\nTop 10 missing columns:")
print(missing.head(10))

# ── 3. Correlation Heatmap (numeric columns) ───────────────
numeric_cols = train.select_dtypes(include=[np.number])
top_corr = numeric_cols.corr()['SalePrice'].abs().sort_values(ascending=False).head(11).index
corr_matrix = numeric_cols[top_corr].corr()

plt.figure(figsize=(12, 8))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', square=True)
plt.title('Top 10 Features Correlated with SalePrice')
plt.tight_layout()
plt.savefig('plot3_correlation_heatmap.png', dpi=150)
plt.show()
print("Plot 3 saved!")

# ── 4. Top 5 features vs SalePrice ────────────────────────
top_features = ['OverallQual', 'GrLivArea', 'GarageCars', 'TotalBsmtSF', 'FullBath']

fig, axes = plt.subplots(1, 5, figsize=(20, 5))
for i, feat in enumerate(top_features):
    axes[i].scatter(train[feat], train['SalePrice'], alpha=0.4, color='steelblue', s=10)
    axes[i].set_xlabel(feat)
    axes[i].set_ylabel('SalePrice')
    axes[i].set_title(f'{feat} vs SalePrice')

plt.tight_layout()
plt.savefig('plot4_top_features.png', dpi=150)
plt.show()
print("Plot 4 saved!")