import pandas as pd
from sklearn.model_selection import train_test_split
import joblib

from src.data_generator import generate_data
from src.preprocessing import preprocess_data
from src.model import train_model
from src.evaluate import evaluate_model
from src.visualize import plot_performance, plot_confusion_matrix

# Step 1: Generate Data
df = generate_data()

# Step 2: Preprocess
df = preprocess_data(df)

# Step 3: Visualize
plot_performance(df)

# Step 4: Split
X = df.drop('performance', axis=1)
y = df['performance']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Step 5: Train Model
model = train_model(X_train, y_train)

# Step 6: Evaluate
y_pred, cm = evaluate_model(model, X_test, y_test)

# Step 7: Visualize Confusion Matrix
plot_confusion_matrix(cm)

# Step 8: Save Model
joblib.dump(model, "models/model.pkl")

# Step 9: Save Predictions
output = X_test.copy()
output['Actual'] = y_test
output['Predicted'] = y_pred

output.to_csv("outputs/predictions.csv", index=False)

print("Project executed successfully!")