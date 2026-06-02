from sklearn.linear_model import LogisticRegression
import joblib

X = [
    [8.5, 80],
    [7.0, 60],
    [9.0, 90],
    [6.5, 50],
    [8.0, 70]
]

y = [1, 0, 1, 0, 1]

model = LogisticRegression()

model.fit(X, y)

joblib.dump(model, "placement_model.pkl")

print("Model Trained Successfully")