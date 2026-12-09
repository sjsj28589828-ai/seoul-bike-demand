from pathlib import Path

import pandas as pd


# 이 스크립트와 같은 폴더에 있는 CSV 파일의 경로를 만듭니다.
csv_path = Path(__file__).with_name("SeoulBikeData.csv")

# latin1 인코딩으로 CSV 파일을 읽어 데이터 표(DataFrame)를 만듭니다.
data = pd.read_csv(csv_path, encoding="latin1")

# 데이터의 맨 앞에서 5개 행을 출력합니다.
print("처음 5개 행:")
print(data.head())

# 데이터의 전체 행 개수와 열 개수를 출력합니다.
print("\n전체 행과 열 개수:")
print(f"행: {data.shape[0]}, 열: {data.shape[1]}")

# CSV에 들어 있는 모든 열 이름을 출력합니다.
print("\n전체 열 이름:")
print(data.columns.tolist())

# 각 열에서 비어 있는 값(결측치)이 몇 개인지 출력합니다.
print("\n열별 결측치 개수:")
print(data.isna().sum())