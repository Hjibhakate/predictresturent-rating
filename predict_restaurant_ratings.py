# Import required libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Load the dataset
df = pd.read_csv('Dataset .csv')  # Replace with your actual file path

# Drop irrelevant columns
columns_to_drop = [
    'Restaurant ID', 'Restaurant Name', 'Address', 'Locality', 
    'Locality Verbose', 'Rating color', 'Rating text'
]
df_cleaned = df.drop(columns=columns_to_drop)

# Handle missing values in 'Cuisines'
imputer = SimpleImputer(strategy='most_frequent')
df_cleaned['Cuisines'] = imputer.fit_transform(df_cleaned[['Cuisines']]).ravel()


# Encode categorical features
categorical_cols = df_cleaned.select_dtypes(include='object').columns
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df_cleaned[col] = le.fit_transform(df_cleaned[col])
    label_encoders[col] = le

# Define features and target
X = df_cleaned.drop(columns=['Aggregate rating'])
y = df_cleaned['Aggregate rating']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train a Decision Tree Regressor
model = DecisionTreeRegressor(random_state=42)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error: {mse}")
print(f"R-squared Score: {r2}")

# Feature importance
importances = pd.Series(model.feature_importances_, index=X.columns)
importances = importances.sort_values(ascending=False)
print("\nTop Influential Features:")
print(importances.head(10))
