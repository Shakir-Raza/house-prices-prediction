import pandas as pd
import numpy as np

all_data = pd.read_csv('cleaned_data.csv')

# ── New features ───────────────────────────────────────────
all_data['TotalSF'] = (all_data['TotalBsmtSF'] + 
                        all_data['1stFlrSF'] + 
                        all_data['2ndFlrSF'])

all_data['TotalBathrooms'] = (all_data['FullBath'] + 
                               0.5 * all_data['HalfBath'] +
                               all_data['BsmtFullBath'] + 
                               0.5 * all_data['BsmtHalfBath'])

all_data['TotalPorchSF'] = (all_data['OpenPorchSF'] + 
                             all_data['EnclosedPorch'] +
                             all_data['3SsnPorch'] + 
                             all_data['ScreenPorch'])

all_data['HouseAge'] = all_data['YrSold'] - all_data['YearBuilt']
all_data['RemodAge'] = all_data['YrSold'] - all_data['YearRemodAdd']
all_data['IsRemodeled'] = (all_data['YearBuilt'] != all_data['YearRemodAdd']).astype(int)
all_data['HasPool'] = (all_data['PoolArea'] > 0).astype(int)
all_data['HasGarage'] = (all_data['GarageArea'] > 0).astype(int)
all_data['HasBasement'] = (all_data['TotalBsmtSF'] > 0).astype(int)
all_data['HasFireplace'] = (all_data['Fireplaces'] > 0).astype(int)

# ── Log transform skewed numeric features ─────────────────
numeric_cols = all_data.select_dtypes(include=[np.number]).columns
skewed = all_data[numeric_cols].apply(lambda x: x.skew()).sort_values(ascending=False)
skewed_cols = skewed[abs(skewed) > 0.75].index
for col in skewed_cols:
    all_data[col] = np.log1p(all_data[col])

all_data.to_csv('featured_data.csv', index=False)
print("✅ Feature engineering done! → featured_data.csv")
print(f"Shape: {all_data.shape}")