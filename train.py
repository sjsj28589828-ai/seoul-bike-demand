import json
import sys
from pathlib import Path

import joblib    # 학습한 모델을 파일로 저장하거나 불러오는 도구
import numpy as np   # 수치 계산을 위한 라이브러리 보통 np라고 줄여서부름
import pandas as pd  # 데이터 분석을 위한 라이브러리, 보통 pd라고 줄여서 부름
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor


# train.py가 있는 폴더에서 자전거 CSV를 찾아 읽고 data에 저장한다.
# 파일의 문자가 올바르게 읽히도록 latin1 인코딩을 지정한다.
project_dir = Path(__file__).parent
data = pd.read_csv(project_dir / "SeoulBikeData.csv", encoding="latin1")

# 대여 서비스가 운영된 시간의 데이터만 남긴다.
data = data.loc[data["Functioning Day"] == "Yes"].copy()

# 날짜는 일/월/연도 순서로 읽고, 월요일은 0부터 요일 번호를 만든다.
dates = pd.to_datetime(data["Date"], format="%d/%m/%Y")
temperature_column = next(
    column for column in data.columns if column.startswith("Temperature(")
)

# 날짜에서 월과 요일을 만들고, 요청한 입력 항목만 선택한다.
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

# 날짜를 그룹으로 나누어 같은 날짜의 기록이 여러 세트에 섞이지 않게 한다.
# 먼저 최종평가용 날짜 20%를 분리하고, 나머지에서 검증용 25%를 분리한다.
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

# 숫자형 항목은 중앙값으로, 휴일 여부는 가장 자주 나오는 값으로 결측치를 채운다.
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


# 기본 설정의 세 회귀 모델을 검증 데이터에서 비교한다.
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

    # 파이프라인을 학습 데이터로만 학습하고 검증 데이터의 예측값을 구한다.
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

# 검증 지표만 저장하고 출력한다. 최종평가 데이터는 여기서 사용하지 않는다.
comparison = pd.DataFrame(comparison_rows)
comparison.to_csv(project_dir / "model_comparison.csv", index=False)

# 랜덤 포레스트의 하이퍼파라미터 조합 8개를 같은 학습/검증 데이터로 비교한다.
tuning_rows = []
for n_estimators in [100, 300]:
    for max_depth in [None, 20]:
        for min_samples_leaf in [1, 2]:
            tuned_model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                random_state=42,
            )
            tuned_pipeline = Pipeline(
                steps=[
                    ("preprocessor", make_preprocessor()),
                    ("model", tuned_model),
                ]
            )

            # 각 조합은 학습 데이터로만 학습하고 검증 데이터에서 점수를 계산한다.
            tuned_pipeline.fit(X_train, y_train)
            tuned_predictions = tuned_pipeline.predict(X_validation)
            tuning_rows.append(
                {
                    "n_estimators": n_estimators,
                    "max_depth": "None" if max_depth is None else max_depth,
                    "min_samples_leaf": min_samples_leaf,
                    "Validation R2": r2_score(y_validation, tuned_predictions),
                    "Validation MAE": mean_absolute_error(
                        y_validation, tuned_predictions
                    ),
                    "Validation RMSE": mean_squared_error(
                        y_validation, tuned_predictions
                    )
                    ** 0.5,
                }
            )

# 8개 조합의 검증 결과를 저장하고, 기본 랜덤 포레스트와 최고 설정을 비교한다.
tuning_results = pd.DataFrame(tuning_rows)
tuning_results.to_csv(project_dir / "tuning_results.csv", index=False)
best_tuning = tuning_results.loc[tuning_results["Validation R2"].idxmax()]
baseline_random_forest = comparison.loc[
    comparison["Model"] == "랜덤 포레스트 회귀"
].iloc[0]

print("검증 데이터 모델 비교 결과:")
print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
print("\n랜덤 포레스트 하이퍼파라미터 비교 결과:")
print(
    tuning_results.to_string(
        index=False, float_format=lambda value: f"{value:.4f}"
    )
)
print("\n검증 R² 기준 최고 튜닝 설정:")
print(
    f"n_estimators={int(best_tuning['n_estimators'])}, "
    f"max_depth={best_tuning['max_depth']}, "
    f"min_samples_leaf={int(best_tuning['min_samples_leaf'])}, "
    f"R²={best_tuning['Validation R2']:.4f}"
)
if best_tuning["Validation R2"] > baseline_random_forest["Validation R2"]:
    print("기본 랜덤 포레스트보다 좋아 튜닝 설정을 선택합니다.")
else:
    print("기본 랜덤 포레스트가 같거나 더 좋아 기본 설정을 선택합니다.")
print("\n학습/검증/최종평가 행 수:")
print(f"{len(X_train)} / {len(X_validation)} / {len(final_indices)}")
print("비교 결과를 model_comparison.csv에 저장했습니다.")
print("튜닝 결과를 tuning_results.csv에 저장했습니다.")

# 검증 결과로 확정한 설정을 학습 데이터와 검증 데이터에 합쳐 다시 학습한다.
X_train_validation = features.iloc[train_validation_indices]
y_train_validation = target.iloc[train_validation_indices]
X_final = features.iloc[final_indices]
y_final = target.iloc[final_indices]

selected_settings = {
    "n_estimators": 300,
    "max_depth": None,
    "min_samples_leaf": 1,
    "random_state": 42,
}
final_pipeline = Pipeline(
    steps=[
        ("preprocessor", make_preprocessor()),
        ("model", RandomForestRegressor(**selected_settings)),
    ]
)
final_pipeline.fit(X_train_validation, y_train_validation)

# 설정 선택에는 사용하지 않은 최종평가 세트의 성능을 한 번 계산한다.
final_predictions = final_pipeline.predict(X_final)
final_metrics = {
    "r2": r2_score(y_final, final_predictions),
    "mae": mean_absolute_error(y_final, final_predictions),
    "rmse": mean_squared_error(y_final, final_predictions) ** 0.5,
}

# 전처리와 모델이 함께 들어 있는 파이프라인을 저장한다.
models_dir = project_dir / "models"
models_dir.mkdir(exist_ok=True)
joblib.dump(final_pipeline, models_dir / "bike_model.joblib", compress=3)

# 실행에 사용한 최종 설정, 입력 항목, 분할 방식, 버전을 JSON으로 기록한다.
date_counts = {
    "train": int(dates.iloc[train_indices].nunique()),
    "validation": int(dates.iloc[validation_indices].nunique()),
    "final_evaluation": int(dates.iloc[final_indices].nunique()),
}
row_counts = {
    "train": len(X_train),
    "validation": len(X_validation),
    "train_plus_validation": len(X_train_validation),
    "final_evaluation": len(X_final),
}
model_info = {
    "target": "Rented Bike Count",
    "selected_settings": selected_settings,
    "input_columns": features.columns.tolist(),
    "final_evaluation_metrics": final_metrics,
    "data_split": {
        "method": "GroupShuffleSplit grouped by Date",
        "random_state": 42,
        "target_proportions_by_date": {
            "train": 0.60,
            "validation": 0.20,
            "final_evaluation": 0.20,
        },
        "actual_date_counts": date_counts,
        "actual_row_counts": row_counts,
        "details": [
            "최종평가 날짜 20%를 먼저 분리했습니다.",
            "남은 날짜에서 검증용 25%를 분리해 전체의 약 20%로 구성했습니다.",
            "최종 모델은 학습 및 검증 데이터를 합쳐 학습했습니다.",
            "최종평가 데이터는 지표 계산에만 사용했습니다.",
        ],
    },
    "package_versions": {
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
    },
}
with (project_dir / "model_info.json").open("w", encoding="utf-8") as info_file:
    json.dump(model_info, info_file, ensure_ascii=False, indent=2)

print("\n확정 설정으로 재학습한 최종평가 결과:")
print(
    f"R²={final_metrics['r2']:.4f}, "
    f"MAE={final_metrics['mae']:.4f}, "
    f"RMSE={final_metrics['rmse']:.4f}"
)
print(f"선택 설정: {selected_settings}")
print("모델을 models/bike_model.joblib에 저장했습니다.")
print("평가 결과와 모델 정보를 model_info.json에 저장했습니다.")