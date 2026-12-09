from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor


# 이 파일과 같은 폴더에 있는 원본 CSV를 읽습니다.
project_dir = Path(__file__).parent
data = pd.read_csv(project_dir / "SeoulBikeData.csv", encoding="latin1")

# 대여 서비스가 운영된 시간의 데이터만 남깁니다.
data = data.loc[data["Functioning Day"] == "Yes"].copy()

# 날짜는 일/월/연도 순서로 읽고, 월요일은 0부터 요일 번호를 만듭니다.
dates = pd.to_datetime(data["Date"], format="%d/%m/%Y")
temperature_column = next(
    column for column in data.columns if column.startswith("Temperature(")
)

# 날짜에서 월과 요일을 만들고, 요청한 입력 항목만 선택합니다.
features = pd.DataFrame(
    {
        "Hour": data["Hour"],
        "Month": dates.dt.month,
        "Weekday": dates.dt.day_of_week,
        "Temperature": data[temperature_column],
        "Humidity(%)": data["Humidity(%)"],
        "Wind speed (m/s)": data["Wind speed (m/s)"],
        "Rainfall(mm)": data["Rainfall(mm)"],
        "Snowfall (cm)": data["Snowfall (cm)"],
        "Holiday": data["Holiday"],
    }
)
target = data["Rented Bike Count"]

# 날짜를 그룹으로 나누어 같은 날짜의 기록이 여러 세트에 섞이지 않게 합니다.
# 먼저 최종평가용 날짜 20%를 분리하고, 나머지에서 검증용 25%를 분리합니다.
date_splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_validation_indices, final_indices = next(
    date_splitter.split(features, target, groups=dates)
)

train_validation_features = features.iloc[train_validation_indices]
train_validation_target = target.iloc[train_validation_indices]
train_validation_dates = dates.iloc[train_validation_indices]

validation_splitter = GroupShuffleSplit(
    n_splits=1, test_size=0.25, random_state=42
)
train_relative_indices, validation_relative_indices = next(
    validation_splitter.split(
        train_validation_features,
        train_validation_target,
        groups=train_validation_dates,
    )
)

train_indices = train_validation_indices[train_relative_indices]
validation_indices = train_validation_indices[validation_relative_indices]

X_train = features.iloc[train_indices]
y_train = target.iloc[train_indices]
X_validation = features.iloc[validation_indices]
y_validation = target.iloc[validation_indices]

# 숫자형 항목은 중앙값으로, 휴일 여부는 가장 자주 나오는 값으로 결측치를 채웁니다.
numeric_features = [
    "Hour",
    "Month",
    "Weekday",
    "Temperature",
    "Humidity(%)",
    "Wind speed (m/s)",
    "Rainfall(mm)",
    "Snowfall (cm)",
]
categorical_features = ["Holiday"]


def make_preprocessor():
    """각 모델의 입력 항목을 학습 데이터에 맞춰 처리합니다."""
    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )


# 기본 설정의 세 회귀 모델을 검증 데이터에서 비교합니다.
models = {
    "선형 회귀": LinearRegression(),
    "의사결정트리 회귀": DecisionTreeRegressor(random_state=42),
    "랜덤 포레스트 회귀": RandomForestRegressor(random_state=42),
}

comparison_rows = []
for model_name, model in models.items():
    model_pipeline = Pipeline(
        steps=[("preprocessor", make_preprocessor()), ("model", model)]
    )

    # 파이프라인을 학습 데이터로만 학습하고 검증 데이터의 예측값을 구합니다.
    model_pipeline.fit(X_train, y_train)
    validation_predictions = model_pipeline.predict(X_validation)

    comparison_rows.append(
        {
            "Model": model_name,
            "Validation R2": r2_score(y_validation, validation_predictions),
            "Validation MAE": mean_absolute_error(
                y_validation, validation_predictions
            ),
            "Validation RMSE": mean_squared_error(
                y_validation, validation_predictions
            )
            ** 0.5,
        }
    )

# 검증 지표만 저장하고 출력합니다. 최종평가 데이터는 여기서 사용하지 않습니다.
comparison = pd.DataFrame(comparison_rows)
comparison.to_csv(project_dir / "model_comparison.csv", index=False)

print("검증 데이터 모델 비교 결과:")
print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
print("\n학습/검증/최종평가 행 수:")
print(f"{len(X_train)} / {len(X_validation)} / {len(final_indices)}")
print("비교 결과를 model_comparison.csv에 저장했습니다.")