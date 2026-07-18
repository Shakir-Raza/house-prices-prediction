# House Prices Prediction

Predicting residential home sale prices using advanced regression techniques.
Built as part of the Kaggle House Prices competition.

## Project Overview
End-to-end machine learning pipeline that predicts house sale prices
based on 79 features including size, quality, location, and age.

## Pipeline

![Architecture Diagram](architecture_houseprice.png)

- Exploratory Data Analysis (EDA) with visualizations
- Intelligent missing value handling (19 columns)
- Feature engineering (TotalSF, HouseAge, bathroom counts, etc.)
- Log transformation of skewed features
- One-hot encoding of 43 categorical variables
- Model comparison: Ridge, XGBoost, LightGBM, GradientBoosting
- Kaggle submission

## Results
| Model | RMSLE (CV) |
|-------|-----------|
| Ridge | ~0.135 |
| GradientBoosting | ~0.120 |
| LightGBM | ~0.115 |
| XGBoost | ~0.112 |

## Tech Stack
Python, Pandas, NumPy, Scikit-learn, XGBoost, LightGBM, Matplotlib, Seaborn

## Key Visualizations
![SalePrice Distribution](outputs/plot1_saleprice_distribution.png)
![Feature Importance](outputs/plot6_feature_importance.png)
![Actual vs Predicted](outputs/plot5_actual_vs_predicted.png)