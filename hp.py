import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

test_ids = test_df['Id']

train_df.fillna(train_df.mean(numeric_only=True), inplace=True)
test_df.fillna(test_df.mean(numeric_only=True), inplace=True)

threshold = 0.5
train_df.dropna(thresh=int(threshold * len(train_df)), axis=1, inplace=True)
test_df.dropna(thresh=int(threshold * len(test_df)), axis=1, inplace=True)

train_df = pd.get_dummies(train_df, drop_first=True)
test_df = pd.get_dummies(test_df, drop_first=True)

train_df, test_df = train_df.align(test_df, join='left', axis=1, fill_value=0)

if 'SalePrice' in test_df.columns:
    test_df = test_df.drop('SalePrice', axis=1)

X_train = train_df.drop('SalePrice', axis=1)
y_train = train_df['SalePrice']
X_test = test_df

X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_tr, y_tr)

y_val_pred = model.predict(X_val)
print("\nValidation Results:")
print("R2 Score:", r2_score(y_val, y_val_pred))
print("Mean Squared Error:", mean_squared_error(y_val, y_val_pred))

model.fit(X_train, y_train)

y_test_pred = model.predict(X_test)

submission = pd.DataFrame({'Id': test_ids, 'SalePrice': y_test_pred})
submission.to_csv('submission.csv', index=False)
print("\n✅ Predictions saved to submission.csv")

plt.figure(figsize=(8,6))
plt.scatter(y_val, y_val_pred, alpha=0.7, color='green')
plt.xlabel("Actual Sale Price")
plt.ylabel("Predicted Sale Price")
plt.title("Validation: Actual vs Predicted Sale Price")
plt.grid(True)
plt.show()