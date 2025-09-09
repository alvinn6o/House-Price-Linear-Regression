import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, ShuffleSplit
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import warnings

# suppressing warnings that do not affect analysis
warnings.filterwarnings("ignore", category=RuntimeWarning)

def remove_outliers(df, columns, multiplier=2.0):
    for col in columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - multiplier * IQR
        upper = Q3 + multiplier * IQR
        df = df[(df[col] >= lower) & (df[col] <= upper)]
    return df


data_file_path = 'data/train.csv'
df = pd.read_csv(data_file_path)

FEATURES = ['YearBuilt', 'GrLivArea', 'LotArea', 'GarageArea']
target = 'SalePrice'
df = df[FEATURES + [target]].copy()
#print(df)

# clean yearbuilt -> age (in years)s
current_year = 2025
df['HouseAge'] = current_year - df['YearBuilt']

FEATURES = ['HouseAge', 'GrLivArea', 'LotArea', 'GarageArea']
df = df[FEATURES + [target]].copy()
#print(df.describe())

# remove extreme outliers
df = remove_outliers(df, FEATURES + [target])


X = df[FEATURES]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_scaled = scaler.transform(X)

regressor = LinearRegression()
regressor.fit(X_train_scaled, y_train)

pred = regressor.predict(X_test_scaled)

mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))
r2 = r2_score(y_test, pred)

cv = ShuffleSplit(n_splits=5, test_size=0.2, random_state=1)
r2s = cross_val_score(regressor, X_scaled, y, cv=cv)

print(f'Mean Absolute Error: ${mae:,.0f}')
print(f'Root Mean Squared Error: ${rmse:,.0f}')
print(f'R²: {r2:.3f}')
print(f"CV R²: mean={r2s.mean():.3f}, std={r2s.std():.3f}")

plt.figure(figsize=(12, 4))

# actual vs predicted
plt.subplot(1, 3, 1)
plt.scatter(y_test, pred, alpha=0.6)
lims = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
plt.plot(lims, lims, 'r--', linewidth=2)
plt.xlabel("Actual SalePrice")
plt.ylabel("Predicted SalePrice")
plt.title(f"Actual vs Predicted (R² = {r2:.3f})")

# plot residuals
plt.subplot(1, 3, 2)
residuals = y_test - pred
plt.scatter(pred, residuals, alpha=0.6)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel("Predicted SalePrice")
plt.ylabel("Residuals")
plt.title("Residuals Plot")

# residual distribution
plt.subplot(1, 3, 3)
plt.hist(residuals, bins=20, alpha=0.7, edgecolor='black')
plt.xlabel("Residuals")
plt.ylabel("Frequency")
plt.title("Residuals Distribution")

plt.tight_layout()
plt.show()
