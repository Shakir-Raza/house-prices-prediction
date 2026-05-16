import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import cross_val_score
from xgboost import XGBRegressor
import warnings
warnings.filterwarnings('ignore')

all_data = pd.read_csv('encoded_data.csv')
target = pd.read_csv('target.csv').squeeze()
n_train = len(target)
train_X = all_data[:n_train]

scaler = RobustScaler()
train_X_scaled = scaler.fit_transform(train_X)

model = XGBRegressor(n_estimators=2000, learning_rate=0.05,
                     max_depth=3, subsample=0.8,
                     colsample_bytree=0.8, random_state=42, verbosity=0)
model.fit(train_X_scaled, target)
preds = model.predict(train_X_scaled)

# ── Plot: Actual vs Predicted ──────────────────────────────
plt.figure(figsize=(8, 6))
plt.scatter(target, preds, alpha=0.4, color='steelblue', s=15)
plt.plot([target.min(), target.max()],
         [target.min(), target.max()], 'r--', linewidth=2)
plt.xlabel('Actual log(SalePrice)')
plt.ylabel('Predicted log(SalePrice)')
plt.title('Actual vs Predicted SalePrice')
plt.tight_layout()
plt.savefig('plot5_actual_vs_predicted.png', dpi=150)
plt.show()
print("Plot 5 saved!")

# ── Plot: Feature Importance ───────────────────────────────
feat_names = all_data.columns[:n_train] if hasattr(all_data.columns, '__iter__') else range(train_X.shape[1])
importances = pd.Series(model.feature_importances_,
                         index=all_data.columns).sort_values(ascending=False).head(15)

plt.figure(figsize=(10, 6))
importances.plot(kind='bar', color='coral', edgecolor='white')
plt.title('Top 15 Most Important Features (XGBoost)')
plt.ylabel('Importance Score')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('plot6_feature_importance.png', dpi=150)
plt.show()
print("Plot 6 saved!")