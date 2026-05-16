import pandas as pd
import numpy as np

all_data = pd.read_csv('featured_data.csv')

# ── Drop low-value columns ─────────────────────────────────
drop_cols = ['Utilities', 'Street', 'PoolQC']
all_data = all_data.drop(columns=drop_cols, errors='ignore')

# ── One-hot encode all categorical columns ─────────────────
all_data = pd.get_dummies(all_data)
print(f"Shape after encoding: {all_data.shape}")

all_data.to_csv('encoded_data.csv', index=False)
print("✅ Encoding done! → encoded_data.csv")