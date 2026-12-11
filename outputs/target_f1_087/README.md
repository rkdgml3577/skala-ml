# 독성 예측 F1 0.87 목표 실험

목표 지표는 **label 1(비독성)의 F1**이다. 목표 달성 여부는 실제 측정 결과로 판단한다.

## 실행

프로젝트 루트에서:

```bash
.venv/bin/python -u outputs/target_f1_087/run_experiments.py > outputs/target_f1_087/run.log 2>&1
```

## 평가 절차

1. DAY2와 같은 seed, fingerprint 그룹 생성, 6:2:2 분할을 재현한다.
2. 기존 test 1,670행은 평가하지 않는다. test 라벨은 기존 층화 분할을 재현할 때만 사용한다.
3. 학습 5,009행의 동일 지문 그룹을 유지한 3-fold OOF로 후보를 비교한다.
4. 상수·중복 열 제거, 결측 대체, SVM의 물성 표준화는 각 학습 fold에서 적합한다.
5. OOF에서 모델/두 모델 혼합 가중치/임계값을 결정하고 JSON으로 저장한다.
6. 결정을 고정한 뒤 기존 validation 1,670행에서 선택 모델과 사전에 지정한 기본 RF/LGB를 평가한다.

OOF 최적 F1은 모델과 임계값을 고르는 데 쓴 **선택 점수**이므로 독립적인 최종 성능이 아니다.
validation도 이전 DAY2 개발에서 이미 사용한 데이터이므로 완전히 새 외부 평가로 해석하지 않는다.
현재 검증은 동일 지문 그룹 유지 방식이며, 새로운 골격에 대한 scaffold 성능은 따로 확인해야 한다.
현재 validation 점수를 이전 test 점수와 빼서 개선폭으로 보고하지 않는다.

## 후보

- 기본 RF / LightGBM: 기존 지문 + 물성 및 파생변수(F3).
- RF / LightGBM: F3 + Morgan count radius 2(F6).
- LightGBM / ExtraTrees: 입체정보를 포함한 Morgan count + RDKit 물성 확장.
- LightGBM: radius 3 count + 물성.
- SVM: 제공 ECFP/FCFP 또는 radius 2/3 chiral count의 Tanimoto 커널, C=1/10/100.
- SVM 커널은 구조 커널 80% + 학습 fold에서 표준화한 물성 RBF 커널 20%로 사전 고정한다.

SVM의 sigmoid(decision_function)는 결합용 점수이며 **보정된 독성/비독성 확률이 아니다**.
SVM 저장 모델을 재사용할 때 `features.npz`의 학습 분자 특징과 모델 파일의 학습 인덱스가 필요하다.

## 산출물

- `manifest.json`: 데이터/노트북/실행 스크립트 해시, 라이브러리 버전, 특성 정의.
- `splits.csv`: 행별 분할과 그룹.
- `oof_search.csv`, `oof_predictions.npz`: 학습 OOF 선택 결과.
- `selection_locked_before_validation.json`: validation 평가 전에 고정한 선택.
- `validation_results.csv`, `validation_predictions.csv`: 검증 결과와 행별 예측.
- `*.joblib`, `features.npz`: 모델과 재현용 특징.
- `run.log`: 실행 기록.

## API 근거

- [RDKit fingerprint generator](https://rdkit.org/docs/source/rdkit.Chem.rdFingerprintGenerator.html)
- [scikit-learn SVC precomputed kernel](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html)
