import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

from sklearn.datasets import load_breast_cancer

raw_data = load_breast_cancer()
X = pd.DataFrame(raw_data.data, columns=raw_data.feature_names)
y = pd.Series(raw_data.target, name="target")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

X_missing = X_train_scaled.copy()

np.random.seed(42)
missing_indices = np.random.choice(X_missing.size, 20, replace=False)
X_missing.flat[missing_indices] = np.nan

imputer = SimpleImputer(strategy="mean")
X_imputed = imputer.fit_transform(X_missing)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(random_state=42))
])

pipeline.fit(X_train, y_train)

y_pred_pipeline = pipeline.predict(X_test)

pipeline_accuracy = accuracy_score(y_test, y_pred_pipeline)

print(pipeline_accuracy)
print(classification_report(y_test, y_pred_pipeline))

rf_model = RandomForestClassifier(random_state=42)

rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)

rf_accuracy = accuracy_score(y_test, y_pred_rf)

print(rf_accuracy)
print(classification_report(y_test, y_pred_rf))

param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [None, 5, 10]
}

grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=5
)

grid.fit(X_train, y_train)

grid_predictions = grid.predict(X_test)

grid_accuracy = accuracy_score(y_test, grid_predictions)

print(grid.best_params_)
print(grid.best_score_)
print(grid_accuracy)