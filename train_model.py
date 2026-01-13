import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import joblib

# 1) 데이터 불러오기 (예: abalone.csv)
df = pd.read_csv("abalone.csv")

# 컬럼명 예시: Sex, Length, Diameter, Height, Whole weight, Shucked weight
X = df[["Sex", "Length", "Diameter", "Height", "Whole weight"]]
y = df["Shucked weight"]

# 2) 전처리 + 모델
preprocess = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["Sex"]),
        ("num", "passthrough", ["Length", "Diameter", "Height", "Whole weight"])
    ]
)

model = RandomForestRegressor(
    n_estimators=300,
    random_state=42
)

pipe = Pipeline(steps=[("prep", preprocess), ("model", model)])

# 3) 학습
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
pipe.fit(X_train, y_train)

# 4) 성능 확인(선택)
pred = pipe.predict(X_test)
print("R2:", r2_score(y_test, pred))

# 5) 등급 컷(분위수) 계산 (전체 y 기준 or train 기준 중 택1)
q20 = np.quantile(y, 0.2)
q80 = np.quantile(y, 0.8)

artifact = {
    "pipeline": pipe,
    "q20": float(q20),
    "q80": float(q80)
}

joblib.dump(artifact, "abalone_grader.joblib")
print("Saved: abalone_grader.joblib")
