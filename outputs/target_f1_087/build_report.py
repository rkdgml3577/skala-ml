"""Create a reviewable notebook and Korean summary from completed experiments."""
from pathlib import Path
import json
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent
oof = pd.read_csv(OUT / 'oof_search.csv').sort_values('F1', ascending=False)
valid = pd.read_csv(OUT / 'validation_results.csv')
selected = json.loads((OUT / 'selection_locked_before_validation.json').read_text())
winner = valid.loc[valid.model.eq('OOF_selected')].iloc[0]
baseline = valid.loc[valid.model.eq('RF_F3@OOF_threshold')].iloc[0]
lgb_baseline = valid.loc[valid.model.eq('LGB_F3@OOF_threshold')].iloc[0]


def markdown_table(df):
    headers = list(df.columns)
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---']*len(headers)) + ' |']
    for row in df.itertuples(index=False, name=None):
        lines.append('| ' + ' | '.join(f'{x:.4f}' if isinstance(x, float) else str(x) for x in row) + ' |')
    return '\n'.join(lines)


description = f'''# 독성 예측 — F1 0.87 목표 실험

목표: **label 1(비독성) F1 0.87**.

현재 선택 모델의 기존 validation F1은 **{winner.F1:.4f}**이며 목표는 **{'달성' if winner.F1 >= .87 else '미달성'}**이다.
현재 validation 기준 목표까지 **{max(0, .87-winner.F1)*100:.2f}%p** 남았다.
이번 실행의 RF+OOF 임계값 기준점 대비 차이는 **{(winner.F1-baseline.F1)*100:+.2f}%p**이다.
LGB+OOF 임계값 기준점 대비 차이는 **{(winner.F1-lgb_baseline.F1)*100:+.2f}%p**로 작다.
독성 오판은 LGB 기준점 **{int(lgb_baseline.toxic_missed)}건 → {int(winner.toxic_missed)}건**으로 증가했다.
따라서 이번 선택을 독성 검출까지 개선한 확정적인 우승 모델로 간주하지 않는다.
기존 test 0.8197과는 평가 표본이 달라 직접 개선폭을 계산하지 않는다. 이번 실행은 test를 평가하지 않았다.

## 실험 목적과 절차

- 최신 DAY2에 이미 있는 Morgan count/RF 실험을 참고해 13개 후보를 동일 조건에서 비교했다.
- DAY2와 같은 분할: train 5,009개, validation 1,670개, 기존 test 1,670개 유지.
- 동일한 fingerprint를 가진 분자를 같은 fold에 넣은 train 3-fold OOF를 사용했다.
- 원래 지문+물성, count/입체정보/전체 RDKit 물성, Tanimoto SVM(C=1/10/100)을 비교했다.
- 상수/중복 열 제거, 결측 대체 및 표준화는 각 학습 fold에서 적합했다.
- 모델/블렌딩 가중치/임계값은 train OOF로 고정한 뒤 validation에 적용했다.
- SVM의 sigmoid margin은 결합용 점수이며 보정된 확률이 아니다.

## OOF에서 고정한 선택

모델: `{selected['models']}`  
가중치: `{selected['weights']}`  
임계값: `{selected['threshold']:.3f}`  
OOF 선택 F1: `{selected['oof_selection_f1']:.4f}`

OOF 선택 점수는 후보/임계값을 고르는 데 사용했으므로 독립적인 최종 성능 추정치가 아니다.
validation도 이전 개발에서 이미 사용된 데이터이다. 새 외부 데이터에서 0.87을 달성했다는 의미가 아니다.

## 같은 validation에서의 비교

{markdown_table(valid[['model','F1','AUC','toxic_recall','toxic_missed','threshold']])}

`toxic_recall`: 실제 독성을 독성으로 찾아낸 비율. `toxic_missed`: 독성을 비독성으로 오판한 건수.

## 다음 판단

이 실험만으로 F1 0.87을 보장할 수 없다. 동일 지문 그룹 분할에서 성능이 좋아도 새로운 골격에서의 성능은 별도 검증해야 한다.
독립적인 확인을 위해 후보 구성을 고정하고 다른 분할/외부 자료에서 재검증한다.
추가 모델을 검토한다면 분자 그래프 학습이나 적절한 외부 사전학습 표현처럼 다른 정보를 제공하는 방향을 평가한다.
현재 test는 재튜닝에 사용하지 않는다.
'''
(OUT / '실험결과.md').write_text(description, encoding='utf-8')


def md(text):
    return dict(cell_type='markdown', metadata={}, source=text.splitlines(keepends=True))


def code(source, output, execution_count):
    return dict(cell_type='code', metadata={}, source=source.splitlines(keepends=True),
                execution_count=execution_count,
                outputs=[dict(output_type='stream', name='stdout', text=output.splitlines(keepends=True))])


cells = [md(description), md('## 전체 후보 OOF 결과\n\n선택용 비교이며 test 성능이 아닙니다.'),
         code("from pathlib import Path\nimport pandas as pd\nROOT = Path.cwd()\nif not (ROOT / 'train.csv').exists():\n    ROOT = ROOT.parent.parent\nOUT = ROOT / 'outputs' / 'target_f1_087'\noof = pd.read_csv(OUT / 'oof_search.csv').sort_values('F1', ascending=False)\nprint(oof.to_string(index=False))\n", oof.to_string(index=False)+'\n',1),
         md('## 검증 결과 및 재현\n\n명령은 프로젝트 루트에서 실행합니다. 기존 DAY2 노트북은 수정하지 않았습니다.\n\n```bash\n.venv/bin/python -u outputs/target_f1_087/run_experiments.py\n.venv/bin/python outputs/target_f1_087/build_report.py\n```'),
         code("valid = pd.read_csv(OUT / 'validation_results.csv')\nprint(valid.to_string(index=False))\n",valid.to_string(index=False)+'\n',2)]
notebook = dict(nbformat=4, nbformat_minor=5,
                metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
                              language_info=dict(name='python', version='3.11')),
                cells=cells)
for i,c in enumerate(cells):
    c['id'] = f'target087-{i}'
path = ROOT / '독성예측_F1_087_실험결과.ipynb'
path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding='utf-8')
print(path)
print('Validation F1:', winner.F1)
