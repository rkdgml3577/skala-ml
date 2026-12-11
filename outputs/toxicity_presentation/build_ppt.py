from pathlib import Path
import json
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent.parent
x=pd.read_csv(ROOT/'train.csv',usecols=['SMILES','clogp','label'])
p=Chem.MolFromSmarts('[c][N+](=O)[O-]')
mols=[Chem.MolFromSmiles(s) for s in x.SMILES]
hit=pd.Series([m.HasSubstructMatch(p) for m in mols],index=x.index)
tox=x.label.eq(0)
a=x.loc[hit]; b=x.loc[~hit]
strata=pd.cut(x.clogp,[-5,2,3,4,5,10],right=False)
rows=[]; num=den=0
for interval in strata.cat.categories:
 mask=strata.eq(interval); n1=int((mask&hit).sum()); n0=int((mask&~hit).sum())
 r1=float(tox[mask&hit].mean()); r0=float(tox[mask&~hit].mean())
 keep=n1>=5 and n0>=5
 if keep:
  w=n1*n0/(n1+n0); num+=w*(r1-r0); den+=w
 rows.append([str(interval),n1,r1,n0,r0,keep])
pd.DataFrame(rows,columns=['clogp区間','nitro_n','nitro_toxic_rate','other_n','other_toxic_rate','included']).to_csv(OUT/'stratified_results.csv',index=False)
# Actual dataset molecule, with the matched atoms highlighted.
i=hit[hit].index[0]; mol=mols[i]
Draw.MolToFile(mol,str(OUT/'nitro_example.png'),size=(1050,650),highlightAtoms=list(mol.GetSubstructMatch(p)))
prs=Presentation(); prs.slide_width=Inches(13.333); prs.slide_height=Inches(7.5)
BG='101A2B'; WHITE='F0F4FA'; MUTED='A9B8CF'; TEAL='4DD6C0'; RED='FF8C80'
def rgb(h): return RGBColor.from_string(h)
def box(s,x,y,w,h,text,size=22,color=WHITE,bold=False,fill=None):
 if fill:
  sh=s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)); sh.fill.solid(); sh.fill.fore_color.rgb=rgb(fill); sh.line.fill.background()
 else: sh=s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
 tf=sh.text_frame; tf.word_wrap=True
 for j,line in enumerate(text.split('\n')):
  pp=tf.paragraphs[0] if j==0 else tf.add_paragraph(); pp.text=line; pp.font.name='Apple SD Gothic Neo'; pp.font.size=Pt(size); pp.font.color.rgb=rgb(color); pp.font.bold=bold; pp.space_after=Pt(12)
 return sh
notes=[]
def slide(title,sub,note):
 s=prs.slides.add_slide(prs.slide_layouts[6]); s.background.fill.solid(); s.background.fill.fore_color.rgb=rgb(BG)
 box(s,.65,.35,12,.35,'MOLECULAR TOXICITY  /  구조 기반 탐색',12,TEAL)
 box(s,.65,.95,12,1,title,30,bold=True); box(s,.65,1.95,12,.65,sub,17,MUTED)
 box(s,.65,7.05,11,.25,'분석: train.csv · eda_toxicity.py  |  label 0 = 독성, 1 = 비독성',10,MUTED)
 box(s,12,7.02,.7,.3,str(len(prs.slides)),12,TEAL)
 s.notes_slide.notes_text_frame.text=note; notes.append((title,note)); return s
def table(s,headers,data,y=2.85,widths=None):
 sh=s.shapes.add_table(len(data)+1,len(headers), Inches(.7), Inches(y), Inches(11.9), Inches(.55*(len(data)+1))).table
 if widths:
  for c,w in zip(sh.columns,widths):c.width=Inches(w)
 for r,vals in enumerate([headers]+data):
  for c,v in enumerate(vals):
   cell=sh.cell(r,c);cell.text=str(v);cell.fill.solid();cell.fill.fore_color.rgb=rgb('23364E' if r==0 else '18263B')
   for pp in cell.text_frame.paragraphs:
    pp.font.name='Apple SD Gothic Neo';pp.font.size=Pt(17);pp.font.color.rgb=rgb(TEAL if r==0 else WHITE)
 return sh
s=slide('독성 구조의 신호를 찾고, 지용성의 영향을 검증하다','SMILES → RDKit 부분구조 검색 → 독성 연관성 → clogp 층화 비교', '발표 목적은 지용성만 비교하는 것이 아니다. 화학적으로 해석 가능한 부분구조와 독성 라벨 사이의 관계를 탐색하고, 그 관계가 지용성 차이만으로 설명되는지 점검하는 과정을 소개한다. 인과관계나 임상 안전성 확정은 범위 밖이다.')
box(s,.85,3.0,11.5,1.5,'핵심 질문\n방향족 니트로기의 독성 신호는 지용성이 비슷해도 남는가?',29,bold=True,fill='23364E')
box(s,.85,5.2,11.5,.9,'관찰 결과: 니트로기 보유 집단은 clogp가 더 낮지만, 독성 비율은 더 높았다.',23,TEAL)
s=slide('왜 구조를 살펴보려 했는가?','물성 변수의 상관관계를 넘어, 해석 가능한 구조적 단서를 찾기 위해', '기존 EDA에서 clogp는 강한 단일 신호였다. 그러나 집단 비율만으로 개별 분자를 판정할 수 없다. 구조 경보를 찾아 어떤 부분구조가 독성 라벨과 연결되는지 확인한다. 화학적 개연성은 탐색의 출발점이며 검증된 기전의 증명은 아니다.')
box(s,.85,2.9,5.5,2.65,'물성 중심 질문\n지용성이 높을수록 독성 비율이 높은가?\n입력: clogp 같은 연속 수치',23,fill='23364E')
box(s,6.65,2.9,5.8,2.65,'구조 중심 질문\n특정 부분구조가 독성과 연결되는가?\n입력: SMILES의 원자·결합 패턴',23,fill='23364E')
box(s,.85,6,11.5,.6,'두 접근을 연결하는 질문: 구조의 신호가 물성 차이로 설명되는가?',22,TEAL)
s=slide('분석 대상과 라벨을 먼저 확인했다','8,349개 분자 · 구조 지문 3,072개 · 물성 4개', 'EDA 기록에서 결측 0건, RDKit 파싱 성공 8349건을 확인했다. 이 발표의 수치들은 train.csv를 다시 읽어 계산했다. label의 시험 종말점과 노출 조건은 현재 자료만으로 확정하지 않았다.')
table(s,['항목','내용'],[['구조 표현','SMILES: 원자와 결합을 문자열로 표현'],['물성','MolWt, clogp, sa_score, qed'],['독성 있음','label = 0 · 3,807개 · 45.6%'],['독성 없음','label = 1 · 4,542개 · 54.4%'],['중요한 전제','label이 나타내는 구체적인 독성 시험·조건은 추가 확인 필요']],widths=[3,8.9])
s=slide('RDKit으로 방향족 니트로기를 검출했다','SMILES를 분자 그래프로 변환하고 SMARTS 패턴을 검색', 'Chem.MolFromSmiles로 분자를 읽고 Chem.MolFromSmarts로 패턴을 만든 뒤 HasSubstructMatch로 유무를 판단한다. [c]는 방향족 탄소, [N+](=O)[O-]는 니트로기 표현이다. 이미지에 강조된 원자는 실제 train.csv의 첫 번째 매칭 분자의 원자다. 구조 경보 검출은 독성 판정과 다르다.')
box(s,.85,2.8,6,2.8,'① SMILES → Chem.MolFromSmiles\n② SMARTS: [c][N+](=O)[O-]\n③ HasSubstructMatch → 보유 여부\n④ 검출된 원자를 분자 그림에 표시',21,fill='23364E')
s.shapes.add_picture(str(OUT/'nitro_example.png'), Inches(7.15), Inches(2.8),width=Inches(5.1))
box(s,.85,6.1,11.5,.55,'전체 8,349개 중 52개 검출 · 구조 경보 유무를 해석 가능한 특성으로 생성',22,TEAL)
s=slide('보유 집단에서 독성 비율이 높았다','전체 평균과 비교한 수치와, 비보유 집단과 비교한 수치를 구분', '니트로기 보유 52개 중 36개가 독성이고 16개는 비독성이다. 비보유 집단에서는 8297개 중 3771개가 독성이다. 전체 평균 대비 차이는 23.6%p, 비보유 대비 차이는 약 23.8%p다. 이 값은 집단 관찰 비율이며 새 분자의 개별 확률이 아니다.')
table(s,['집단','분자 수','독성 수','독성 비율'],[['전체','8,349','3,807','45.6%'],['니트로기 없음',f'{len(b):,}',f'{int(tox[~hit].sum()):,}',f'{tox[~hit].mean()*100:.1f}%'],['니트로기 있음','52','36','69.2%']])
box(s,.85,5.45,11.5,.95,'전체 평균 대비 +23.6%p  |  비보유 집단 대비 +23.8%p\n니트로기가 있어도 16개는 비독성으로 관찰됨',22,TEAL)
s=slide('여기서 교란 가능성을 의심했다','니트로기 자체의 신호일까, 보유 분자의 지용성 차이일까?', '이 도식은 검증하려는 통계적 대안이며 인과관계를 단정하는 DAG가 아니다. 구조 보유 여부와 clogp가 관련되어 있고 clogp가 독성과 관련되어 있다면 단순 구조-독성 비교가 물성 차이를 반영할 수 있다. 따라서 집단별 clogp 비교와 같은 clogp 구간 내 독성 비교를 이어서 수행한다.')
box(s,.85,2.9,11.5,1.5,'가능한 설명\n니트로기 보유 집단의 물성 차이 → 독성 비율 차이',27,fill='23364E')
box(s,.85,4.8,11.5,1.4,'검증 방법\n① clogp 분포 비교   ② 같은 clogp 구간 안에서 독성 비율 비교',25,fill='23364E')
s=slide('직접 비교하니 지용성은 오히려 낮았다','clogp가 클수록 지용성이 높음 · clogp ≥ 4는 비교용 기준', 'clogp 4는 이 분석에서 높은 지용성 비율을 비교하기 위한 기준이며 보편적인 지용성/비지용성 판정선이 아니다. 평균과 중앙값, 기준 이상 비율이 모두 니트로기 집단에서 낮다. 서로 다른 분자를 비교했으므로 니트로기를 추가하면 clogp가 감소한다고 결론 내릴 수 없다.')
table(s,['지표','니트로기 있음 (52개)','니트로기 없음 (8,297개)'],[['평균 clogp',f'{a.clogp.mean():.2f}',f'{b.clogp.mean():.2f}'],['중앙값 clogp',f'{a.clogp.median():.2f}',f'{b.clogp.median():.2f}'],['clogp ≥ 4 비율',f'{a.clogp.ge(4).mean()*100:.1f}%',f'{b.clogp.ge(4).mean()*100:.1f}%']])
box(s,.85,5.45,11.5,1,'“보유 분자가 더 지용성이 높아서 독성이 높았다”는 설명과 맞지 않음\n단, 이 비교만으로 지용성 영향을 완전히 배제할 수는 없음',22,TEAL)
s=slide('같은 지용성 구간 안에서 다시 비교했다','clogp 층화: [-5, 2), [2, 3), [3, 4), [4, 5), [5, 10)', '각 구간에서 니트로기 유무별 독성 비율을 계산했다. 각 집단 최소 5개 조건으로 4개 구간을 요약에 포함한다. 5~10 구간은 보유 3개로 제외되므로 보정 결과는 해당 4개 구간의 비교다. 구간 내 잔여 clogp 차이는 남을 수 있다.')
data=[]
for interval,n1,r1,n0,r0,keep in rows:
 data.append([interval,str(n1),f'{r1*100:.1f}%',f'{n0:,}',f'{r0*100:.1f}%',f'{(r1-r0)*100:+.1f}%p' if keep else '제외: 보유 3개'])
table(s,['clogp 구간','보유 n','독성 비율','비보유 n','독성 비율','차이'],data)
box(s,.85,6.3,11.6,.45,'비교에 포함된 네 구간 모두에서 니트로기 보유 집단의 독성 비율이 높았음',20,TEAL)
s=slide('층화 후에도 연관성이 남았다','4개 비교 가능 구간의 독성 비율 차이를 가중평균', '기존 코드의 가중치 w=n1*n0/(n1+n0)를 사용해 구간별 위험 차이를 평균했다. 결과는 약 27.1%p다. 이는 조정된 위험 차이의 탐색적 요약이며 개인별 독성 확률이나 인과효과가 아니다. 기존 EDA의 보정 전 23.6%p는 전체 평균 대비 값이라 보정 후 비보유 대비 값과 기준이 다르다. 이 발표에서는 비보유 대비 미보정 차이 23.8%p도 표시한다.')
box(s,.85,2.85,5.5,1.6,'비보유 대비 단순 차이\n+23.8%p',29,fill='23364E')
box(s,6.65,2.85,5.7,1.6,f'층화 후 가중평균 차이\n+{num/den*100:.1f}%p',29,TEAL,fill='23364E')
box(s,.85,4.85,11.5,1.45,'가중치: w = 보유 n × 비보유 n / (보유 n + 비보유 n)\n가중평균: Σ(w × 구간별 비율 차이) / Σw\n표본이 매우 적은 구간은 제외하여 탐색적으로 요약',21)
s=slide('과학적으로 말할 수 있는 결론과 한계','연관성의 근거는 강화됐지만, 독성 기전을 입증한 것은 아님', '52개라는 작은 보유 표본, 여러 작용기 탐색에 따른 다중비교, 다른 물성과 골격의 교란, 독성 시험 종말점 미확인, 구간 내 잔여 교란을 고려해야 한다. 구조 경보 부재는 비독성 증거가 아니다. 기존 문서의 진짜 신호/독립적인 기전이라는 표현은 연관성 수준으로 완화한다.')
box(s,.85,2.85,11.5,1.45,'관찰된 결론\n방향족 니트로기는 이 데이터의 독성과 연관되며,\nclogp 구간을 맞춰도 그 연관성이 유지됐다.',25,TEAL,fill='23364E')
box(s,.85,4.65,11.5,1.85,'남는 한계\n보유 표본 52개 · 다른 물성 및 분자 골격의 영향 · 다중비교\n구간 내 잔여 차이 · 독성 시험/조건 미확인\n새 분자의 확률, 인과관계, 비독성 여부를 이 결과만으로 확정할 수 없음',20)
s=slide('다음 단계: 설명 가능한 예측 특성으로 검증','구조 경보를 모델에 추가한 뒤, 새로운 골격에서도 도움이 되는지 평가', '완료된 것은 구조 검색과 집단 통계, clogp 층화 분석이다. 아직 구조 경보 기반 예측 모델이나 추가 통계 검증은 수행하지 않았다. 후속 분석은 종말점 확인, 신뢰구간과 다중비교 점검, 물성 및 골격 보정, 구조 경보 추가 전후의 scaffold 분할 성능 비교이다. SMARTS 버전과 데이터 전처리를 고정해 재현 가능하게 유지한다.')
box(s,.85,2.8,11.5,2.0,'① label이 나타내는 독성 시험·조건 확인\n② 표본 불확실성·다중비교·다른 물성/골격 영향 점검\n③ 구조 경보 + fingerprint + 물성으로 예측 모델 비교\n④ 경보 추가 전후 성능을 골격 분할 검증으로 평가',22,fill='23364E')
box(s,.85,5.15,11.5,.75,'목표: “위험 구조가 있다”를 해석 가능한 근거로 사용하고, 예측력을 검증',22,TEAL)
box(s,.85,6.1,11.5,.75,'출처: train.csv · eda_toxicity.py (§3-14, §3-15)\nRDKit: rdkit.org/docs/GettingStartedInPython.html · OECD QSAR Assessment Framework (2023)',12,MUTED)
prs.save(OUT/'분자구조_독성_분석과정.pptx')
(OUT/'발표자_노트.md').write_text('\n\n'.join(f'## {j}. {t}\n\n{n}' for j,(t,n) in enumerate(notes,1)),encoding='utf-8')
print('Saved',OUT/'분자구조_독성_분석과정.pptx', 'slides',len(prs.slides))
