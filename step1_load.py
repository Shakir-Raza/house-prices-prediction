import pandas as pd
import numpy as np

# Load data
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

# Basic info
print("=== TRAIN SHAPE ===")
print(train.shape)  # rows, columns

print("\n=== TEST SHAPE ===")
print(test.shape)

print("\n=== FIRST 5 ROWS ===")
print(train.head())

print("\n=== COLUMN NAMES ===")
print(train.columns.tolist())

print("\n=== DATA TYPES ===")
print(train.dtypes.value_counts())

print("\n=== TARGET VARIABLE (SalePrice) ===")
print(train['SalePrice'].describe())