
from pathlib import Path
from importlib import import_module

try:
    pd = import_module("pandas")
except ModuleNotFoundError as exc:
    if exc.name != "pandas":
        raise
    raise SystemExit(
        "pandas is not installed in the selected Python environment. "
        "Install it with: python -m pip install pandas"
    ) from exc

try:
    metrics = import_module("sklearn.metrics")
except ModuleNotFoundError as exc:
    if exc.name not in {"sklearn", "scikit-learn"}:
        raise
    raise SystemExit(
        "scikit-learn is not installed in the selected Python environment. "
        "Install it with: python -m pip install scikit-learn"
    ) from exc

accuracy_score = metrics.accuracy_score
classification_report = metrics.classification_report
confusion_matrix = metrics.confusion_matrix

BASE_DIR = Path(__file__).parent

try:
    joblib = import_module("joblib")
except ModuleNotFoundError as exc:
    if exc.name != "joblib":
        raise
    raise SystemExit(
        "joblib is not installed in the selected Python environment. "
        "Install it with: python -m pip install joblib"
    ) from exc

# Load trained model
model = joblib.load(
    BASE_DIR / "models" / "isl_random_forest.joblib"
)

# Load separate testing dataset
test_data = pd.read_csv(
    BASE_DIR / "processed" / "test.csv"
)

X_test = test_data.iloc[:, :-1]
y_test = test_data.iloc[:, -1]

print("Testing samples:", len(X_test))
print("Features:", X_test.shape[1])

# Make predictions
predictions = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, predictions)

print("\n================================")
print("       TEST RESULTS")
print("================================")

print(f"Test Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        predictions,
        labels=list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
        zero_division=0
    )
)

# Confusion matrix
print("\nConfusion Matrix:")
print(
    confusion_matrix(
        y_test,
        predictions,
        labels=list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    )
)
