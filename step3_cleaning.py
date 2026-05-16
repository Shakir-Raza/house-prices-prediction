import pandas as pd
import numpy as np

train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

# Save original size
print(f"Train shape before cleaning: {train.shape}")

# ── 1. Remove outliers ─────────────────────────────────────
# From Plot 4 we saw 2 houses with huge GrLivArea but cheap price
train = train[~((train['GrLivArea'] > 4000) & (train['SalePrice'] < 200000))]
print(f"Train shape after removing outliers: {train.shape}")

# ── 2. Combine train and test for cleaning ─────────────────
# We clean both together so transformations are consistent
all_data = pd.concat([train.drop('SalePrice', axis=1), test], ignore_index=True)
print(f"Combined shape: {all_data.shape}")

# ── 3. Fill categorical missing = "None" ───────────────────
# These aren't truly missing — they mean the feature doesn't exist
none_cols = [
    'PoolQC', 'MiscFeature', 'Alley', 'Fence', 'FireplaceQu',
    'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond',
    'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2',
    'MasVnrType'
]
for col in none_cols:
    all_data[col] = all_data[col].fillna('None')

# ── 4. Fill numeric missing = 0 ────────────────────────────
# No garage/basement means 0 area, 0 cars, etc.
zero_cols = [
    'GarageYrBlt', 'GarageArea', 'GarageCars',
    'BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF',
    'BsmtFullBath', 'BsmtHalfBath', 'MasVnrArea'
]
for col in zero_cols:
    all_data[col] = all_data[col].fillna(0)

# ── 5. LotFrontage — fill with neighborhood median ─────────
# Houses in same neighborhood likely have similar lot frontage
all_data['LotFrontage'] = all_data.groupby('Neighborhood')['LotFrontage'].transform(
    lambda x: x.fillna(x.median())
)

# ── 6. Fill remaining with mode ────────────────────────────
mode_cols = ['MSZoning', 'Electrical', 'KitchenQual',
             'Exterior1st', 'Exterior2nd', 'SaleType', 'Functional', 'Utilities']
for col in mode_cols:
    all_data[col] = all_data[col].fillna(all_data[col].mode()[0])

# ── 7. Check remaining missing ─────────────────────────────
remaining = all_data.isnull().sum()
remaining = remaining[remaining > 0]
print(f"\nRemaining missing values: {len(remaining)} columns")
print(remaining)

# ── 8. Save cleaned data ───────────────────────────────────
all_data.to_csv('cleaned_data.csv', index=False)
train_target = np.log1p(train['SalePrice'])
train_target.to_csv('target.csv', index=False)

print("\n✅ Cleaning done!")
print(f"Cleaned data saved → cleaned_data.csv")
print(f"Log-transformed target saved → target.csv")