# 독성 예측 모델 탐색 결과

## 최종 선택

검증 데이터에서 가장 높은 F1을 낸 제한된 2모델 조합을 선택했다.

- `lgb_A_r3`: 25%
- `lgb_rich`: 75%
- 개발 데이터 그룹 OOF에서 다시 정한 최종 임계값: 0.18
- 학습 구간 그룹 OOF F1: 0.81697
- 별도 검증 F1: 0.82520
- 전체 개발 데이터 그룹 OOF F1: 0.82065
- 기존 잠금 테스트 F1: 0.82341
- 기존 잠금 테스트 ROC-AUC: 0.88371

`lgb_A_r3`는 기존 A 피처에 chirality를 포함한 radius 3 Morgan count
fingerprint를 추가한다. `lgb_rich`는 chirality Morgan radius 2/3, feature
Morgan, AtomPair, Topological Torsion, MACCS, ErG, RDKit descriptor, SMARTS
flag와 제공된 ECFP/FCFP/PTFP를 사용한다. 연속형 물성 및 descriptor에는
각 학습 폴드에서 계산한 상·하위 1% winsorization을 적용했다.

## 요청받은 0.39 앙상블

LightGBM A/B 산술평균과 ECFP Tanimoto SVM을 다시 50:50으로 결합했다.
최종 가중치는 A 25%, B 25%, SVM 50%이며 임계값은 0.39로 고정했다.

- 학습 구간 그룹 OOF F1: 0.81145
- 별도 검증 F1: 0.82298
- 기존 잠금 테스트 F1: 0.82432

SVM 단독 테스트 F1은 0.80574여서 큰 비중을 줄 근거는 확인되지 않았다.

## 탐색 범위와 판정

총 39개 후보군을 조사했다. LightGBM의 여러 fingerprint 조합과 규제,
Random Forest, Extra Trees, Tanimoto SVM, 물성 RBF SVM, MLP, Mordred
descriptor, Chemprop 그래프 모델, CheMeleon frozen embedding 및 fine-tuning을
포함했다. 단일 모델의 최고 학습 구간 그룹 OOF F1은 0.81981이었고,
사전학습 모델 fine-tuning 최고값은 0.79946이었다.

목표 F1 0.88은 누수 없는 그룹 분할에서 재현되지 않았다. 0.88을 달성했다고
표시하지 않으며, 현재 데이터와 검증 방식에서 확인된 최선의 별도 검증 F1은
0.82520이다.

## 누수 방지

- 동일한 제공 fingerprint를 가진 행이 서로 다른 폴드에 들어가지 않도록 그룹 분할했다.
- 결측값 대체, 상·하위 1% 경계, 상수 피처 제거와 피처 선택은 학습 폴드에서만 계산했다.
- threshold는 OOF 예측으로만 결정했다.
- 라벨은 피처 생성에 사용하지 않았다.
- 기존 잠금 테스트는 마지막 보고용으로만 사용했고, 0.0009의 테스트 차이로 모델을 재선택하지 않았다.

## 산출물

- `best_predict_output_최강희.csv`: 최종 선택 모델의 927개 제출 예측
- `best_prediction_details.csv`: 모델별 확률, 최종 확률과 라벨
- `final_selection_before_test.json`: 테스트 평가 전에 잠근 가중치와 임계값
- `best_test_results.json`: 기존 잠금 테스트 평가
- `shortlist_validation.csv`: 제한된 LightGBM 조합의 검증 비교
- `user_recipe/predict_output_최강희.csv`: 요청받은 임계값 0.39 앙상블 제출 예측
- `user_recipe/prediction_details.csv`: 임계값 0.39 앙상블의 상세 확률
