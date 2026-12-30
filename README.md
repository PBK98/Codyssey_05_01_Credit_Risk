# 5-1 합성 금융 데이터의 신용 리스크

과제 데이터 생성 절차를 재현하고 규칙 기반, 회귀, 분류 모델을 동일 분할에서 비교합니다.

## 설치 및 실행

Python 3.10 이상을 사용합니다. 프로젝트 루트에서 실행합니다.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

```sh
python -m src.data_gen
python -m src.main
```

`finance_data.csv`와 `outputs/credit_forest.joblib`은 로컬에 생성됩니다. 5-2에서 두 파일을 입력으로 사용합니다.

## 실험 결과와 한계

| 모델 | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| 규칙 5개 | .8940 | .5593 | .5500 | .5546 | 0.7455 |
| Logistic balanced | .8785 | .4965 | .8750 | .6335 | .9505 |
| Random Forest balanced | .8965 | .5447 | .8375 | .6601 | .9428 |

다섯 규칙의 경계값은 과제의 합성 변수 범위에 맞춰 실험 전에 고정한 값입니다. 규칙의 AUC는 이진 출력을 점수로 사용한 기준값입니다. 10,000행을 시드 42로 층화 분할하고 Train 내부 5겹 F1로 포레스트 설정을 선택했습니다. Alpha가 커지면 Lasso 계수가 0으로 수축합니다. Ridge α=.01의 RMSE는 약 30.13, MAE 23.93, R² .8612입니다. 전체 Alpha 표는 [결과 JSON](outputs/results.json)에 있습니다.

소득, 최근 연체 횟수, 부채 비율은 생성 수식에 직접 들어가며 중요도가 높게 나타납니다. 클래스 가중치는 연체 양성에 더 큰 손실을 부여해 규칙보다 재현율을 높였습니다. 예시 정책의 0.35/0.65 기준은 합성 데이터에서 승인·보류·거절을 분리해 보는 설정입니다.

[혼동 행렬](outputs/confusion.png) · [ROC](outputs/roc.png) · [규제 계수 변화](outputs/coefficients.png) · [특징 중요도](outputs/importance.png)

[학습 노트](doc/학습_가이드.md) · [교차 검증 기록](PROJECT_REVIEW.md)
