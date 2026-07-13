import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv("Metro_Interstate_Traffic_Volume.csv")

# Display first 5 rows
print("First 5 Rows:")
print(df.head())

# Dataset information
print("\nDataset Info:")
print(df.info())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())


df['date_time'] = pd.to_datetime(
    df['date_time'],
    format='mixed',
    dayfirst=True,
    errors='coerce'
)

# Remove rows with invalid dates
df = df.dropna(subset=['date_time'])


df['Year'] = df['date_time'].dt.year
df['Month'] = df['date_time'].dt.month
df['Day'] = df['date_time'].dt.day
df['Hour'] = df['date_time'].dt.hour

numeric_cols = df.select_dtypes(include=np.number).columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())


X = df[['Year', 'Month', 'Day', 'Hour',
        'temp', 'rain_1h', 'snow_1h', 'clouds_all']]

y = df['traffic_volume']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)

print("\nModel Evaluation")
print("----------------")
print("R2 Score :", r2_score(y_test, y_pred))
print("MSE      :", mean_squared_error(y_test, y_pred))
print("RMSE     :", np.sqrt(mean_squared_error(y_test, y_pred)))


result = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': y_pred
})

print("\nActual vs Predicted")
print(result.head(10))

plt.figure(figsize=(12,6))
plt.plot(y_test.values[:100], label="Actual")
plt.plot(y_pred[:100], label="Predicted")
plt.xlabel("Samples")
plt.ylabel("Traffic Volume")
plt.title("Traffic Volume Prediction")
plt.legend()
plt.grid(True)
plt.show()