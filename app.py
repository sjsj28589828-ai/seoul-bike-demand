import json
import math
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd


# 모델과 설정 파일을 이 app.py가 있는 폴더에서 찾습니다.
APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "bike_model.joblib"
INFO_PATH = APP_DIR / "model_info.json"


def load_model_and_columns():
    """저장된 모델과 학습 당시 입력 열 목록을 읽습니다."""
    if not MODEL_PATH.is_file():
        print(f"모델 파일을 찾을 수 없습니다: {MODEL_PATH}")
        print("models/bike_model.joblib 파일이 있는지 확인해 주세요.")
        return None, None

    if not INFO_PATH.is_file():
        print(f"모델 설정 파일을 찾을 수 없습니다: {INFO_PATH}")
        return None, None

    try:
        with INFO_PATH.open("r", encoding="utf-8") as info_file:
            model_info = json.load(info_file)
        model = joblib.load(MODEL_PATH)
    except (OSError, json.JSONDecodeError) as error:
        print(f"모델 파일을 읽지 못했습니다: {error}")
        return None, None
    except Exception as error:
        print(f"모델을 불러오는 중 문제가 생겼습니다: {error}")
        return None, None

    input_columns = model_info.get("input_columns")
    model_columns = list(getattr(model, "feature_names_in_", []))
    if not isinstance(input_columns, list) or input_columns != model_columns:
        print("모델과 model_info.json의 입력 열 목록이 서로 맞지 않습니다.")
        return None, None

    return model, input_columns


def ask_date():
    """날짜를 YYYY-MM-DD 형식으로 입력받아 확인합니다."""
    while True:
        date_text = input("날짜 (YYYY-MM-DD): ").strip()
        try:
            selected_date = datetime.strptime(date_text, "%Y-%m-%d").date()
            if selected_date.strftime("%Y-%m-%d") != date_text:
                raise ValueError
            return selected_date
        except ValueError:
            print("날짜 형식이 올바르지 않습니다. 예: 2018-05-01")


def ask_integer(prompt, minimum, maximum):
    """정수와 허용 범위를 확인하면서 다시 입력받습니다."""
    while True:
        value_text = input(prompt).strip()
        try:
            value = int(value_text)
        except ValueError:
            print("정수로 입력해 주세요.")
            continue

        if not minimum <= value <= maximum:
            print(f"{minimum}부터 {maximum} 사이의 값으로 입력해 주세요.")
            continue
        return value


def ask_number(prompt, minimum=None, maximum=None):
    """유한한 숫자와 필요한 경우 최솟값·최댓값을 확인합니다."""
    while True:
        value_text = input(prompt).strip()
        try:
            value = float(value_text)
        except ValueError:
            print("숫자로 입력해 주세요.")
            continue

        if not math.isfinite(value):
            print("NaN이나 무한대가 아닌 유한한 숫자를 입력해 주세요.")
            continue
        if minimum is not None and value < minimum:
            print(f"{minimum} 이상의 값으로 입력해 주세요.")
            continue
        if maximum is not None and value > maximum:
            print(f"{maximum} 이하의 값으로 입력해 주세요.")
            continue
        return value


def ask_holiday():
    """학습 데이터와 똑같은 휴일 문자열만 허용합니다."""
    allowed_values = {"Holiday", "No Holiday"}
    while True:
        value = input(
            "휴일 여부 (Holiday 또는 No Holiday): "
        ).strip()
        if value in allowed_values:
            return value
        print("Holiday 또는 No Holiday 중 하나를 그대로 입력해 주세요.")


def collect_condition(condition_name=None, ask_for_hour=True):
    """공통 입력 검증을 거쳐 예측 조건을 수집합니다."""
    if condition_name is not None:
        print(f"\n{condition_name} 입력")

    selected_date = ask_date()
    hour = ask_integer("시간 (0~23시): ", 0, 23) if ask_for_hour else None
    temperature = ask_number("기온 (°C): ")
    humidity = ask_number("습도 (0~100%): ", minimum=0, maximum=100)
    wind_speed = ask_number("풍속 (m/s, 0 이상): ", minimum=0)
    rainfall = ask_number("강수량 (mm, 0 이상): ", minimum=0)
    snowfall = ask_number("적설량 (cm, 0 이상): ", minimum=0)
    holiday = ask_holiday()

    # 월과 요일은 날짜에서 계산하며, 요일 번호는 학습 코드처럼 월요일=0입니다.
    condition = {
        "date": selected_date,
        "hour": hour,
        "temperature": temperature,
        "humidity": humidity,
        "wind_speed": wind_speed,
        "rainfall": rainfall,
        "snowfall": snowfall,
        "holiday": holiday,
    }
    return condition


def make_input_frame(condition, input_columns, hours):
    """조건 정보와 시간 목록을 모델 입력 열 이름·순서에 맞춘 표로 만듭니다."""
    rows = []
    for hour in hours:
        input_values = {
            "Hour": hour,
            "Month": condition["date"].month,
            "Weekday": condition["date"].weekday(),
            "Temperature": condition["temperature"],
            "Humidity(%)": condition["humidity"],
            "Wind speed (m/s)": condition["wind_speed"],
            "Rainfall(mm)": condition["rainfall"],
            "Snowfall (cm)": condition["snowfall"],
            "Holiday": condition["holiday"],
        }
        rows.append([input_values[column] for column in input_columns])
    return pd.DataFrame(rows, columns=input_columns)


def predict_condition(model, condition, input_columns, hours):
    """한 조건을 하나 이상의 시간대에 대해 예측하고 원시 값을 반환합니다."""
    input_frame = make_input_frame(condition, input_columns, hours)
    return [float(value) for value in model.predict(input_frame)]


def predict_rentals(model, input_columns):
    """조건 하나의 예상 시간당 대여량을 출력합니다."""
    condition = collect_condition()
    predicted_count = predict_condition(
        model, condition, input_columns, [condition["hour"]]
    )[0]
    approximate_count = max(0, round(predicted_count))
    print(
        f"입력 조건에서 예상되는 시간당 대여 건수: 약 {approximate_count}건"
    )
    print(
        "안내: 특정 대여소의 재고나 실제 이용 가능 대수가 아니라, "
        "과거 서울 데이터의 자전거 운영 시간 조건에 기반한 추정입니다."
    )


def compare_conditions(model, input_columns):
    """두 조건의 입력과 예측을 나란히 보여 주고 원시 예측값으로 차이를 계산합니다."""
    condition_a = collect_condition("조건 A")
    condition_b = collect_condition("조건 B")
    prediction_a = predict_condition(
        model, condition_a, input_columns, [condition_a["hour"]]
    )[0]
    prediction_b = predict_condition(
        model, condition_b, input_columns, [condition_b["hour"]]
    )[0]

    comparison_rows = [
        ("날짜", condition_a["date"].isoformat(), condition_b["date"].isoformat()),
        ("시간", f"{condition_a['hour']}시", f"{condition_b['hour']}시"),
        (
            "기온",
            f"{condition_a['temperature']:g} °C",
            f"{condition_b['temperature']:g} °C",
        ),
        (
            "습도",
            f"{condition_a['humidity']:g}%",
            f"{condition_b['humidity']:g}%",
        ),
        (
            "풍속",
            f"{condition_a['wind_speed']:g} m/s",
            f"{condition_b['wind_speed']:g} m/s",
        ),
        (
            "강수량",
            f"{condition_a['rainfall']:g} mm",
            f"{condition_b['rainfall']:g} mm",
        ),
        (
            "적설량",
            f"{condition_a['snowfall']:g} cm",
            f"{condition_b['snowfall']:g} cm",
        ),
        ("휴일 여부", condition_a["holiday"], condition_b["holiday"]),
        (
            "예상 시간당 대여량",
            f"약 {max(0, round(prediction_a))}건",
            f"약 {max(0, round(prediction_b))}건",
        ),
    ]

    print("\n조건별 예상 대여량 비교")
    print(f"{'항목':<22} | {'조건 A':^22} | {'조건 B':^22}")
    print("-" * 74)
    for label, value_a, value_b in comparison_rows:
        print(f"{label:<22} | {value_a:^22} | {value_b:^22}")

    # 표시용 반올림 전 예측값으로 B-A 차이를 계산합니다.
    difference = prediction_b - prediction_a
    if difference > 0:
        print(f"\n조건 B가 조건 A보다 약 {difference:.2f}건 높게 예상됩니다.")
    elif difference < 0:
        print(
            f"\n조건 B가 조건 A보다 약 {abs(difference):.2f}건 "
            "낮게 예상됩니다."
        )
    else:
        print("\n예상 차이: 0건 (두 조건의 예상 대여량이 같습니다.)")

    print(
        "안내: 이는 조건별 예측 비교이며, 특정 날씨가 변화를 일으켰다는 "
        "인과관계를 증명하지 않습니다."
    )


def analyze_hourly_demand(model, input_columns):
    """날짜와 날씨를 고정하고 0시부터 23시까지의 예측을 비교합니다."""
    condition = collect_condition("시간대별 수요 분석", ask_for_hour=False)
    hours = list(range(24))
    predictions = predict_condition(model, condition, input_columns, hours)

    print("\n시간 / 예상 대여 건수")
    print("시간 | 예상 대여 건수")
    print("-" * 24)
    for hour, prediction in zip(hours, predictions):
        print(f"{hour:>2}시  | 약 {max(0, round(prediction))}건")

    highest_prediction = max(predictions)
    lowest_prediction = min(predictions)
    highest_hours = [
        hour
        for hour, prediction in zip(hours, predictions)
        if math.isclose(prediction, highest_prediction, rel_tol=0, abs_tol=1e-9)
    ]
    lowest_hours = [
        hour
        for hour, prediction in zip(hours, predictions)
        if math.isclose(prediction, lowest_prediction, rel_tol=0, abs_tol=1e-9)
    ]
    highest_labels = ", ".join(f"{hour}시" for hour in highest_hours)
    lowest_labels = ", ".join(f"{hour}시" for hour in lowest_hours)
    print(f"\n예측이 가장 높은 시간: {highest_labels}")
    print(f"예측이 가장 낮은 시간: {lowest_labels}")
    print(
        "안내: 모든 시간에 같은 날씨를 가정한 조건별 비교이며, "
        "실제 시간별 기상 변화나 대여소 재고를 반영하지 않습니다."
    )


def main():
    """모델을 한 번 불러오고 예측·비교·분석 메뉴를 반복해서 제공합니다."""
    model, input_columns = load_model_and_columns()
    if model is None:
        return

    while True:
        print("\n메뉴")
        print("1. 대여량 예측")
        print("2. 두 조건 비교")
        print("3. 시간대별 수요 분석")
        print("0. 종료")
        choice = input("메뉴 선택: ").strip()

        if choice == "1":
            predict_rentals(model, input_columns)
        elif choice == "2":
            compare_conditions(model, input_columns)
        elif choice == "3":
            analyze_hourly_demand(model, input_columns)
        elif choice == "0":
            print("프로그램을 종료합니다.")
            return
        else:
            print("1, 2, 3 또는 0을 입력해 주세요.")


if __name__ == "__main__":
    main()