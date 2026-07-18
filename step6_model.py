
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import RobustScaler
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import warnings
warnings.filterwarnings('ignore')

# ── Load data ──────────────────────────────────────────────
all_data = pd.read_csv('encoded_data.csv')
target = pd.read_csv('target.csv').squeeze()

n_train = len(target)
train_X = all_data[:n_train]
test_X = all_data[n_train:]

# ── Scale ──────────────────────────────────────────────────
scaler = RobustScaler()
train_X = scaler.fit_transform(train_X)
test_X = scaler.transform(test_X)

# ── Models ─────────────────────────────────────────────────
models = {
    'Ridge':    Ridge(alpha=10),
    'XGBoost':  XGBRegressor(n_estimators=2000, learning_rate=0.05,
                              max_depth=3, subsample=0.8,
                              colsample_bytree=0.8, random_state=42,
                              verbosity=0),
    'LightGBM': LGBMRegressor(n_estimators=2000, learning_rate=0.05,
                               max_depth=3, num_leaves=31,
                               random_state=42, verbose=-1),
    'GradBoost': GradientBoostingRegressor(n_estimators=500,
                                            learning_rate=0.05,
                                            max_depth=4, random_state=42)
}

print("=== MODEL COMPARISON (5-fold CV RMSLE) ===\n")
scores = {}
for name, model in models.items():
    cv = cross_val_score(model, train_X, target,
                         scoring='neg_root_mean_squared_error', cv=5)
    rmsle = -cv.mean()
    scores[name] = rmsle
    print(f"{name:15} RMSLE: {rmsle:.5f} (±{cv.std():.5f})")

best_name = min(scores, key=scores.get)
print(f"\n✅ Best model: {best_name} with RMSLE {scores[best_name]:.5f}")

# ── Train best model and predict ──────────────────────────
best_model = models[best_name]
best_model.fit(train_X, target)
preds = np.expm1(best_model.predict(test_X))

# ── Save submission ────────────────────────────────────────
test_ids = pd.read_csv('test.csv')['Id']
submission = pd.DataFrame({'Id': test_ids, 'SalePrice': preds})
submission.to_csv('submission.csv', index=False)
print(f"\n✅ submission.csv saved! Ready to upload to Kaggle.")
print(submission.head())