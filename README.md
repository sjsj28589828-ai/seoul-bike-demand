# 서울 공공자전거 대여량 예측

날씨와 시간에 따른 서울 공공자전거의 시간당 대여량을 예측하는 프로젝트입니다. 저장된 랜덤 포레스트 모델을 사용해 개별 조건을 예측하고, 조건 간 차이 또는 하루 24개 시간대의 예상 수요를 살펴볼 수 있습니다.

## 앱 실행

저장된 모델이 이미 있으므로 앱을 사용할 때는 학습을 다시 실행할 필요가 없습니다. 프로젝트 폴더에서 PowerShell을 열고 다음 명령을 실행합니다.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

PowerShell이 가상환경 활성화를 차단하면 현재 창에서만 실행 정책을 허용할 수 있습니다.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

그 뒤 가상환경 활성화와 앱 실행을 다시 시도합니다. 활성화하지 않고 실행하려면 다음처럼 가상환경의 Python 경로를 직접 사용할 수 있습니다.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

앱 메뉴는 다음 세 기능과 종료로 구성됩니다.

1. **대여량 예측**: 날짜, 시간, 날씨, 휴일 여부를 입력해 해당 조건의 시간당 대여량을 예측합니다.
2. **두 조건 비교**: 조건 A와 조건 B의 예상 대여량을 나란히 표시하고 B-A 차이를 보여 줍니다.
3. **시간대별 수요 분석**: 날짜와 날씨를 입력하고, 시간을 자동으로 0시부터 23시까지 바꾸어 예측합니다.
0을 입력하면 앱을 종료합니다.

날짜는 `YYYY-MM-DD` 형식으로 입력합니다. 휴일 여부에는 학습 데이터와 같은 문자열인 `Holiday` 또는 `No Holiday`를 입력합니다.

### 입력 예시

기능 1을 선택한 뒤 다음과 같이 입력할 수 있습니다.

```text
메뉴 선택: 1
날짜 (YYYY-MM-DD): 2018-05-01
시간 (0~23시): 16
기온 (°C): 20.5
습도 (0~100%): 50
풍속 (m/s, 0 이상): 2.2
강수량 (mm, 0 이상): 0
적설량 (cm, 0 이상): 0
휴일 여부 (Holiday 또는 No Holiday): No Holiday
```

기능 2에서는 같은 입력 항목을 조건 A와 조건 B 각각에 입력합니다. 기능 3에서는 날짜와 날씨, 휴일 여부만 입력하며 시간은 입력하지 않습니다.

## 파일 안내

| 파일 | 역할 |
|---|---|
| `app.py` | 저장된 모델을 불러와 세 가지 예측 기능과 입력 검증을 제공합니다. |
| `models/bike_model.joblib` | 전처리와 랜덤 포레스트가 포함된 저장 모델입니다. joblib 압축 레벨 3으로 저장되어 있습니다. |
| `model_info.json` | 예측 입력 열, 확정 모델 설정, 데이터 분리 방식, 패키지 버전 및 최종평가 지표를 기록합니다. |
| `train.py` | 데이터를 준비하고 모델 비교·튜닝·최종평가를 수행한 뒤 모델과 메타데이터를 생성합니다. |
| `model_comparison.csv` | 선형 회귀, 의사결정트리 회귀, 기본 랜덤 포레스트의 검증 결과입니다. |
| `tuning_results.csv` | 랜덤 포레스트 하이퍼파라미터 8개 조합의 검증 결과입니다. |
| `check_data.py` | 원본 CSV의 일부 행, 크기, 열 이름, 결측치 개수를 출력합니다. |
| `SeoulBikeData.csv` | 학습과 예측의 바탕이 되는 원본 데이터입니다. |
| `requirements.txt` | 실행 및 학습에 필요한 Python 패키지와 버전입니다. |
| `.gitignore` | 가상환경, Python 캐시, 환경 변수 파일 등을 Git에서 제외합니다. |

## 학습과 평가

`train.py`는 CSV를 `latin1` 인코딩으로 읽고 `Functioning Day`가 `Yes`인 운영 시간만 사용합니다. 예측 대상은 `Rented Bike Count`이며 입력은 시간, 날짜에서 추출한 월과 요일, 기온, 습도, 풍속, 강수량, 적설량, 휴일 여부입니다. 날짜 자체와 대여량은 입력 변수에 포함하지 않습니다.

숫자형 결측치는 중앙값으로 채우고, 휴일 여부의 결측치는 최빈값으로 채운 다음 원-핫 인코딩합니다. 이 전처리는 sklearn `Pipeline` 안에 있어 모델 학습 데이터에 맞춰 학습됩니다.

같은 날짜의 기록이 여러 세트에 섞이지 않도록 `GroupShuffleSplit`으로 날짜 그룹을 나눕니다. `random_state=42`를 사용해 최종평가용 날짜 약 20%를 먼저 분리하고, 나머지에서 검증용 날짜 25%를 분리합니다. 전체 비율은 날짜 기준 약 60% / 20% / 20%이며, 실제 사용 데이터에서는 학습 211일, 검증 71일, 최종평가 71일입니다. 각 세트의 행 수는 각각 5,057행, 1,704행, 1,704행입니다.

### 검증 결과

아래는 `model_comparison.csv`의 기본 모델 비교 결과입니다. MAE와 RMSE의 단위는 시간당 대여 건수입니다.

| 모델 | 검증 R² | 검증 MAE | 검증 RMSE |
|---|---:|---:|---:|
| 선형 회귀 | 0.5177 | 340.8656 | 457.9127 |
| 의사결정트리 회귀 | 0.7787 | 183.5593 | 310.2116 |
| 랜덤 포레스트 회귀 (기본 설정) | 0.8898 | 129.4987 | 218.8936 |

`tuning_results.csv`는 `n_estimators` 100/300, `max_depth` None/20, `min_samples_leaf` 1/2의 8개 조합을 비교합니다. 검증 R²가 가장 높은 설정은 `n_estimators=300`, `max_depth=None`, `min_samples_leaf=1`, `random_state=42`이며 검증 R² 0.8918, MAE 128.3890, RMSE 216.9316입니다.

이 설정으로 학습 데이터와 검증 데이터를 합쳐 다시 학습한 모델을 최종평가 데이터에서 측정했습니다. `model_info.json`에 기록된 최종평가 결과는 R² 0.9202, MAE 112.2142, RMSE 180.8589입니다. R²는 결정계수이며 **정답률이나 정확도 92%를 뜻하지 않습니다.**

기존 모델로 앱을 실행할 때는 `app.py`만 실행하면 됩니다. 모델을 다시 만들거나 학습 절차를 반복할 때만 다음 명령을 실행합니다.

```powershell
python train.py
```

`train.py`를 실행하면 모델 비교와 튜닝, 최종평가 및 저장을 다시 수행하고 모델·평가 결과 파일을 갱신합니다. 따라서 단순히 앱을 사용하려는 경우에는 실행하지 마세요.

## 해석 시 한계

- 이 프로그램은 서울 데이터에서 시간당 대여량을 추정합니다. 특정 대여소의 재고나 실제 이용 가능 자전거 수를 예측하지 않습니다.
- 평가는 날짜 단위 무작위 분리 방식입니다. 미래 날짜를 시간 순서대로 떼어 둔 평가가 아니므로 미래 기간의 예측 성능을 검증한 결과는 아닙니다.
- 시간대별 수요 분석은 입력한 날씨가 24시간 내내 같다고 가정합니다. 실제 시간별 기상 변화나 대여소 재고는 반영하지 않습니다.
- 두 조건의 차이는 모델 예측 비교이며, 특정 날씨나 조건이 대여량 변화를 일으켰다는 인과관계를 증명하지 않습니다.

## 데이터 출처와 라이선스

데이터 출처는 UCI Machine Learning Repository의 [Seoul Bike Sharing Demand](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand)입니다. UCI 데이터셋 제작자는 Sathishkumar Veerappampalayam Easwaramoorthy이며, 다음과 같이 출처를 표기합니다.

> Easwaramoorthy, S. (2020). *Seoul Bike Sharing Demand* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5F62R

이 데이터셋은 [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) 라이선스입니다. 데이터를 공유하거나 변경해 사용할 때는 적절한 출처를 표시해야 합니다.

UCI에서 함께 제시하는 관련 논문:

> Sathishkumar, V. E., Park, J., & Cho, Y. (2020). Using data mining techniques for bike sharing demand prediction in metropolitan city. *Computer Communications, 153*, 353–366. https://doi.org/10.1016/j.comcom.2020.02.007