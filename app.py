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


def predict_rentals(model, input_columns):
    """사용자 입력을 학습 때와 같은 열 이름과 순서로 만들어 예측합니다."""
    selected_date = ask_date()
    hour = ask_integer("시간 (0~23시): ", 0, 23)
    temperature = ask_number("기온 (°C): ")
    humidity = ask_number("습도 (0~100%): ", minimum=0, maximum=100)
    wind_speed = ask_number("풍속 (m/s, 0 이상): ", minimum=0)
    rainfall = ask_number("강수량 (mm, 0 이상): ", minimum=0)
    snowfall = ask_number("적설량 (cm, 0 이상): ", minimum=0)
    holiday = ask_holiday()

    # 월과 요일은 날짜에서 계산하며, 요일 번호는 학습 코드처럼 월요일=0입니다.
    input_values = {
        "Hour": hour,
        "Month": selected_date.month,
        "Weekday": selected_date.weekday(),
        "Temperature": temperature,
        "Humidity(%)": humidity,
        "Wind speed (m/s)": wind_speed,
        "Rainfall(mm)": rainfall,
        "Snowfall (cm)": snowfall,
        "Holiday": holiday,
    }

    # model_info.json에 적힌 열 이름과 순서 그대로 한 행의 표를 만듭니다.
    input_row = pd.DataFrame(
        [[input_values[column] for column in input_columns]],
        columns=input_columns,
    )
    predicted_count = float(model.predict(input_row)[0])
    approximate_count = max(0, round(predicted_count))

    print(
        f"입력 조건에서 예상되는 시간당 대여 건수: 약 {approximate_count}건"
    )
    print(
        "안내: 특정 대여소의 재고나 실제 이용 가능 대수가 아니라, "
        "과거 서울 데이터의 자전거 운영 시간 조건에 기반한 추정입니다."
    )


def main():
    """모델을 한 번 불러오고, 예측과 종료 메뉴를 반복해서 제공합니다."""
    model, input_columns = load_model_and_columns()
    if model is None:
        return

    while True:
        print("\n메뉴")
        print("1. 대여량 예측")
        print("0. 종료")
        choice = input("메뉴 선택: ").strip()

        if choice == "1":
            predict_rentals(model, input_columns)
        elif choice == "0":
            print("프로그램을 종료합니다.")
            return
        else:
            print("1 또는 0을 입력해 주세요.")


if __name__ == "__main__":
    main()