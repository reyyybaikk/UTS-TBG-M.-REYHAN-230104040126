import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import pickle
import os

# ==============================
# ABSOLUTE PATH
# ==============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ML_VISITOR_PATH = os.path.join(BASE_DIR, "output", "ml_visitor")
MODEL_PATH = os.path.join(BASE_DIR, "models", "linear_regression_visitor.pkl")

# ==============================
# READ PARQUET
# ==============================
df = pd.read_parquet(ML_VISITOR_PATH)

print("===================================")
print("DATASET AI")
print("===================================")
print(df)

# ==============================
# TRAIN MODEL
# ==============================
X = df[["hour"]]
y = df["visitor_count"]

model = LinearRegression()
model.fit(X, y)

# ==============================
# EVALUATION
# ==============================
y_pred = model.predict(X)
r2 = r2_score(y, y_pred)

print("===================================")
print("MODEL LINEAR REGRESSION BERHASIL")
print("===================================")
print("Koefisien:", model.coef_[0])
print("Intercept:", model.intercept_)
print("R2 Score:", r2)

# ==============================
# SAVE MODEL
# ==============================
with open(MODEL_PATH, "wb") as file:
    pickle.dump(model, file)

print("Model berhasil disimpan di:", MODEL_PATH)

# ==============================
# CONTOH PREDIKSI
# ==============================
test_hour = 12
prediction = model.predict([[test_hour]])[0]

print("===================================")
print(f"Prediksi pengunjung pada jam {test_hour}: {int(prediction)} orang")
print("===================================")