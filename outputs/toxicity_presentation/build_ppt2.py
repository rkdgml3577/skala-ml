# -*- coding: utf-8 -*-
"""구조 경보 확장 분석 발표자료 빌드.
수치 출처: analysis/ 폴더의 6개 스크립트 실행 결과 (train.csv, label 0 = 독성).
  extra_alerts.py          추가 경보 36종 + 공개 카탈로그 검정
  build_alert_features.py  경보 피처 5개 컬럼 생성 → outputs/alert_features.csv
  eval_alert_features.py   피처 추가 전후 5-fold AUC 비교
  discover.py              디스크립터 199개 · 작용기 85종 · 원소 · Murcko 골격 전수 검정
  mine.py                  Morgan 조각 1,020개 전수 마이닝
  leak.py                  스캐폴드 라벨 쏠림 · 무작위 vs 스캐폴드 분할 성능
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

OUT = Path(__file__).resolve().parent

# ── 팔레트 ────────────────────────────────────────────────────────────
# 기존 덱과 동일한 표면/텍스트 토큰. 데이터 마크 색은 dataviz 검증기를 통과한
# 다이버징 한 쌍으로 교체했다 (dark L 0.48-0.67 밴드, CVD ΔE 10.8).
BG, WHITE, MUTED, TEAL, PANEL = "101A2B", "F0F4FA", "A9B8CF", "4DD6C0", "23364E"
EASY = "17283C"                 # 비전공자 설명 띠 배경
MARK_UP, MARK_DOWN = "22A896", "E86352"   # 독성↑ / 독성↓ 데이터 마크
GRID = "2A3C55"


def rgb(h):
    return RGBColor.from_string(h)


# ── 차트 ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "Apple SD Gothic Neo", "axes.unicode_minus": False,
    "figure.facecolor": "#" + BG, "axes.facecolor": "#" + BG,
    "text.color": "#" + WHITE, "axes.labelcolor": "#" + MUTED,
    "xtick.color": "#" + MUTED, "ytick.color": "#" + WHITE,
})


def chart_auc(path):
    """좁은 구간의 소수 값 비교 → 점 그래프.
    막대는 길이가 0에서 시작해야 하므로, 0.65~0.95 구간만 보여줄 때는 점을 쓴다."""
    labels = ["물성 4개만", "물성 4개 + 경보 5개", "지문 전체 (2,052개)", "지문 전체 + 경보 5개"]
    vals = [0.7220, 0.7427, 0.8804, 0.8795]
    fig, ax = plt.subplots(figsize=(11.0, 2.9), dpi=200)
    ypos = list(range(len(vals)))
    for i, v in zip(ypos, vals):
        ax.plot([0.65, v], [i, i], color="#" + GRID, linewidth=1.0, zorder=1)
    ax.scatter(vals, ypos, s=190, color="#" + MARK_UP, zorder=3,
               edgecolors="#" + BG, linewidths=2)
    for i, v in zip(ypos, vals):
        ax.text(v + 0.008, i, f"{v:.4f}", va="center", ha="left",
                fontsize=12, color="#" + WHITE, fontweight="bold")
    ax.set_yticks(ypos, labels, fontsize=12)
    ax.invert_yaxis()
    ax.set_xlim(0.65, 0.95)
    ax.set_ylim(len(vals) - 0.45, -0.55)
    ax.set_xlabel("5-fold 교차검증 AUC  (0.5 = 무작위 추측, 1 = 완벽)", fontsize=11)
    ax.xaxis.grid(True, color="#" + GRID, linewidth=0.8, alpha=0.5)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(path, facecolor="#" + BG)
    plt.close(fig)


def chart_funcgroups(path):
    """극성(독성↑/↓) → 0을 중심으로 한 다이버징 가로 막대. 범례 + 직접 라벨."""
    rows = [("황화물 (티오에터)", 541, 30.5), ("방향족 니트로기", 53, 24.4),
            ("옥사졸", 314, 22.8), ("미분지 알칸", 251, 18.7),
            ("벤젠 고리", 7391, 10.7),
            ("아마이드", 4789, -13.0), ("설폰아마이드", 587, -15.3),
            ("모르폴린", 433, -25.2), ("카복실산", 417, -28.1),
            ("지방족 카복실산", 315, -28.9)]
    rows = sorted(rows, key=lambda r: r[2], reverse=True)
    names = [f"{n}  (n={c:,})" for n, c, _ in rows]
    vals = [v for _, _, v in rows]
    fig, ax = plt.subplots(figsize=(11.0, 3.0), dpi=200)
    ypos = list(range(len(vals)))
    colors = ["#" + (MARK_UP if v > 0 else MARK_DOWN) for v in vals]
    ax.barh(ypos, vals, height=0.6, color=colors)
    for i, v in zip(ypos, vals):
        ax.text(v + (1.1 if v > 0 else -1.1), i, f"{v:+.1f}", va="center",
                ha="left" if v > 0 else "right", fontsize=11, color="#" + WHITE)
    ax.axvline(0, color="#" + MUTED, linewidth=1.2, alpha=0.8)
    ax.set_yticks(ypos, names, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlim(-40, 40)
    ax.set_xlabel("독성 비율 - 기준선 45.6%  (%p)", fontsize=11)
    ax.xaxis.grid(True, color="#" + GRID, linewidth=0.8, alpha=0.6)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="#" + MARK_UP, label="독성 쪽으로 쏠림"),
                       Patch(facecolor="#" + MARK_DOWN, label="비독성 쪽으로 쏠림")],
              loc="lower right", frameon=False, fontsize=11, labelcolor="#" + WHITE)
    fig.tight_layout()
    fig.savefig(path, facecolor="#" + BG)
    plt.close(fig)


chart_auc(OUT / "fig2_auc.png")
chart_funcgroups(OUT / "fig2_funcgroups.png")

# ── 슬라이드 조립 ─────────────────────────────────────────────────────
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
notes = []


def box(s, x, y, w, h, text, size=20, color=WHITE, bold=False, fill=None, space=10):
    if fill:
        sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        sh.fill.solid(); sh.fill.fore_color.rgb = rgb(fill); sh.line.fill.background()
    else:
        sh = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = sh.text_frame; tf.word_wrap = True
    for j, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
        p.text = line; p.font.name = "Apple SD Gothic Neo"; p.font.size = Pt(size)
        p.font.color.rgb = rgb(color); p.font.bold = bold; p.space_after = Pt(space)
    return sh


def slide(title, sub, note):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid(); s.background.fill.fore_color.rgb = rgb(BG)
    box(s, .65, .3, 12, .3, "MOLECULAR TOXICITY  /  구조 경보 확장 분석", 11, TEAL)
    box(s, .65, .72, 12, .8, title, 27, bold=True)
    box(s, .65, 1.62, 12, .5, sub, 15, MUTED)
    box(s, .65, 7.08, 11, .25, "분석: train.csv (8,349개) · analysis/*.py  |  label 0 = 독성, 1 = 비독성", 9, MUTED)
    box(s, 12.1, 7.05, .6, .3, str(len(prs.slides)), 11, TEAL)
    s.notes_slide.notes_text_frame.text = note
    notes.append((title, note))
    return s


def easy(s, text, y=5.85, h=1.15):
    """슬라이드 하단 — 비전공자용 설명 띠."""
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(.65), Inches(y), Inches(12.0), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = rgb(EASY); sh.line.fill.background()
    sh.text_frame.text = ""
    bar = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(.65), Inches(y), Inches(.07), Inches(h))
    bar.fill.solid(); bar.fill.fore_color.rgb = rgb(TEAL); bar.line.fill.background()
    box(s, .92, y + .06, 2.5, .28, "쉽게 말하면", 11, TEAL, bold=True)
    box(s, .92, y + .33, 11.5, h - .38, text, 14, WHITE, space=4)


def table(s, headers, data, y=2.5, widths=None, size=13, rowh=.36):
    sh = s.shapes.add_table(len(data) + 1, len(headers), Inches(.7), Inches(y),
                            Inches(11.9), Inches(rowh * (len(data) + 1))).table
    if widths:
        for c, w in zip(sh.columns, widths):
            c.width = Inches(w)
    for r, vals in enumerate([headers] + data):
        for c, v in enumerate(vals):
            cell = sh.cell(r, c); cell.text = str(v)
            cell.fill.solid(); cell.fill.fore_color.rgb = rgb(PANEL if r == 0 else "18263B")
            cell.margin_top = cell.margin_bottom = Inches(.02)
            for p in cell.text_frame.paragraphs:
                p.font.name = "Apple SD Gothic Neo"; p.font.size = Pt(size)
                p.font.color.rgb = rgb(TEAL if r == 0 else WHITE)
    return sh


# 1 ────────────────────────────────────────────────────────────────────
s = slide("구조 경보를 넓히고, 데이터에 직접 물었다",
          "추가 경보 36종 · 공개 카탈로그 1,148개 규칙 · 디스크립터 199개 · 조각 1,020개 전수 검정",
          "앞선 발표에서 방향족 니트로기 하나를 확인했다. 이번에는 범위를 넓혀 두 가지를 했다. "
          "첫째, 문헌과 공개 카탈로그의 구조 경보를 전부 검정했다. 둘째, 손으로 고르는 대신 SMILES에서 "
          "계산 가능한 모든 특성을 전수 조사했다. 결론은 경보 추가의 실익이 제한적이라는 것과, "
          "이 데이터의 독성 신호가 반응성보다 지용성·투과성 축에 가깝다는 것이다.")
box(s, .85, 2.35, 5.75, 1.5, "① 알려진 경보를 전부 확인\n문헌 36종 + 공개 카탈로그 7종\n→ 니트로기 외에 새 신호가 있나?", 17, fill=PANEL)
box(s, 6.9, 2.35, 5.75, 1.5, "② 데이터에 직접 물어보기\n디스크립터·작용기·골격·조각 전수\n→ 독성 분자의 실제 공통점은?", 17, fill=PANEL)
box(s, .85, 4.1, 11.75, 1.5, "핵심 결론\n새로 추가할 양(+)의 구조 신호는 거의 없었고,\n이 데이터의 독성은 '반응성 구조'보다 '기름에 잘 녹는 정도'에 더 가깝다.", 20, TEAL, bold=True, fill=PANEL)
easy(s, "분자 그림만 보고 '이건 독할 것 같다'를 알아낼 수 있을지 알아본 기록입니다. 결론부터 말하면,\n"
        "위험하다고 알려진 모양을 더 찾는 것보다 '물에 녹나, 기름에 녹나'가 훨씬 중요했습니다.")

# 2 ────────────────────────────────────────────────────────────────────
s = slide("출발점: 니트로기 하나로 충분한가?",
          "확실한 신호였지만 8,349개 중 52개 분자에만 존재 — 적용 범위가 너무 좁다",
          "기존 결론은 방향족 니트로기가 clogp 층화 후에도 +27.1%p로 유지된다는 것이었다. "
          "다만 보유 분자가 52개뿐이라 전체 데이터의 0.6%만 설명한다. "
          "실무에서 쓸 수 있는 신호를 찾으려면 표본이 더 큰 구조를 찾아야 한다는 것이 이번 분석의 출발점이다.")
table(s, ["기존에 확인한 것", "수치", "한계"],
      [["방향족 니트로기 독성 비율", "69.2%  (기준선 45.6%)", "보유 분자 52개 = 전체의 0.6%"],
       ["clogp 층화 후 차이", "+27.1%p 유지", "작은 표본, 다중비교 미보정"],
       ["마이클 수용체 등 교과서 경보", "오히려 비독성 쪽", "설명되지 않은 역방향 결과"],
       ["검출 자체가 안 된 경보", "퀴논·에폭사이드·아조 등 0건", "데이터가 이미 걸러진 집합"]],
      y=2.4, widths=[4.2, 3.6, 4.1], rowh=.44)
box(s, .85, 4.65, 11.75, 1.0, "이번 질문\n① 표본이 더 큰 구조 신호가 있는가?   ② 역방향 결과는 왜 생기는가?", 19, TEAL, bold=True, fill=PANEL)
easy(s, "지난번에 찾은 '니트로기'는 신호가 뚜렷했지만 분자 8,349개 중 52개에만 있는 드문 구조였습니다.\n"
        "52개만 맞혀서는 쓸모가 없으니, 더 흔하면서도 신호가 있는 구조를 찾아보기로 했습니다.")

# 3 ────────────────────────────────────────────────────────────────────
s = slide("문헌 경보 36종을 추가로 검정했다",
          "니트로사민·아지리딘 등 악명 높은 구조는 데이터에 아예 없었다",
          "기존 20종에 없던 36종을 SMARTS로 검색했다. 13종은 0건이다. "
          "표본 20건 이상에서 유의하게 나온 것은 네 개인데, 양의 방향은 융합 방향족 3환뿐이고 그마저 p=0.039로 "
          "다중비교 보정 시 살아남지 않는다. 음의 방향인 카바메이트는 p=9e-13으로 매우 강하다. "
          "구조 경보 부재가 안전의 증거는 아니라는 점을 유지한다.")
table(s, ["추가 검정 구조", "보유", "독성 비율", "기준선 대비", "p값"],
      [["융합 방향족 3환 이상", "116", "55.2%", "+9.7%p", "0.039 (보정 시 탈락)"],
       ["아세트아닐라이드", "555", "40.5%", "−5.4%p", "0.014"],
       ["하이드록실아민", "91", "27.5%", "−18.3%p", "4e-04"],
       ["카바메이트", "318", "26.4%", "−19.9%p", "9e-13"],
       ["니트로사민·아지리딘·무수물·에폭사이드 등 13종", "0", "—", "—", "미검출"]],
      y=2.35, widths=[4.3, 1.2, 1.8, 2.0, 2.6], rowh=.44)
box(s, .85, 5.05, 11.75, .6, "새로 얻은 양(+)의 구조 신호: 사실상 없음", 18, TEAL, bold=True, fill=PANEL)
easy(s, "교과서에서 '위험한 모양'이라고 하는 구조 36가지를 더 찾아봤습니다. 그런데 가장 악명 높은 것들은\n"
        "이 데이터에 단 하나도 없었습니다. 이미 위험한 후보는 걸러낸 뒤의 데이터라는 뜻입니다.")

# 4 ────────────────────────────────────────────────────────────────────
s = slide("공개 경보 카탈로그를 전부 가져다 썼다",
          "제약사·연구기관이 공개한 7종 1,148개 규칙 — RDKit에 내장되어 코드 3줄",
          "손으로 SMARTS를 적는 대신 공개 규칙집을 쓰는 것이 재현성과 범위 면에서 낫다. "
          "RDKit FilterCatalog에 BRENK, PAINS, NIH/BMS, SureChEMBL, Dundee, LINT, Glaxo가 들어 있다. "
          "BRENK와 Dundee는 동일한 105개 규칙이고 NIH와 BMS도 동일한 180개로 확인됐다. "
          "PAINS는 독성이 아니라 어세이 간섭 구조 목록이라는 점을 구분해야 한다.")
table(s, ["카탈로그", "규칙 수", "성격", "걸린 분자", "해당 집단 독성"],
      [["BRENK / Dundee", "105", "반응성·독성 우려 구조", "2,034건 (24.4%)", "50.8%  (+6.9%p)"],
       ["PAINS", "480", "어세이 간섭 (독성 아님)", "201건 (2.4%)", "58.7%  (+13.4%p)"],
       ["NIH / BMS", "180", "스크리닝 부적합 구조", "316건 (3.8%)", "29.1%  (−17.1%p)"],
       ["SureChEMBL", "166", "특허·규제 관점 경보", "682건 (8.2%)", "39.9%  (−6.2%p)"],
       ["LINT", "57", "리드 적합성 경보", "1,918건 (23.0%)", "40.8%  (−6.3%p)"]],
      y=2.35, widths=[2.7, 1.3, 3.5, 2.4, 2.0], rowh=.42)
box(s, .85, 4.9, 11.75, .75, "from rdkit.Chem import FilterCatalog  →  AddCatalog(...BRENK)  →  cat.GetMatches(mol)", 15, TEAL, fill=PANEL)
easy(s, "'이런 모양은 피하라'고 제약회사와 연구소들이 정리해 공개한 규칙 목록이 있습니다. 직접 하나하나\n"
        "적을 필요 없이 라이브러리에 이미 들어 있어서, 1,148개 규칙을 코드 세 줄로 전부 돌렸습니다.")

# 5 ────────────────────────────────────────────────────────────────────
s = slide("개별 규칙 결과: 교과서와 반대인 것이 많았다",
          "니트로기는 재현됐지만, 반응성 그룹 대부분이 비독성 쪽으로 쏠렸다",
          "니트로기 +24.4%p는 기존 결과를 독립적으로 재현한다. 문제는 음의 방향이다. "
          "Boc 카바메이트, 알데하이드, 알파-할로 카보닐, 시아노하이드린은 모두 교과서적 반응성 그룹인데 "
          "일관되게 비독성 쪽이다. 화학적으로 설명되지 않는 방향이며, 라벨이 반응성보다 출처 계열을 "
          "반영할 가능성을 시사한다. 지방족 장쇄는 p=8e-37로 가장 강한데 이는 지용성 대리변수로 봐야 한다.")
table(s, ["규칙", "보유", "독성 비율", "기준선 대비", "해석"],
      [["terminal vinyl", "48", "72.9%", "+27.5%p", "표본 작음"],
       ["nitro group", "53", "69.8%", "+24.4%p", "기존 결과 재현"],
       ["Aliphatic long chain", "966", "64.7%", "+21.6%p", "지용성 대리변수 (p=8e-37)"],
       ["aldehyde", "47", "17.0%", "−28.7%p", "교과서와 반대"],
       ["alpha halo carbonyl", "57", "19.3%", "−26.5%p", "교과서와 반대"],
       ["carbamate, T-Boc", "67", "7.5%", "−38.4%p", "합성 중간체 계열로 추정"]],
      y=2.35, widths=[3.4, 1.2, 1.8, 2.0, 3.5], rowh=.38)
box(s, .85, 5.08, 11.75, .6, "반응성 그룹이 일관되게 '안전' 쪽 → 라벨이 기전보다 화합물 계열을 반영할 가능성", 17, TEAL, bold=True, fill=PANEL)
easy(s, "규칙을 다 돌려보니 니트로기는 지난번과 같게 독성 쪽으로 나왔습니다. 그런데 화학적으로 '반응성이\n"
        "강해서 위험하다'고 알려진 구조들이 오히려 안전한 쪽으로 나왔습니다. 뭔가 다른 이유가 있다는 신호입니다.")

# 6 ────────────────────────────────────────────────────────────────────
s = slide("경보를 5개 컬럼으로 압축해 피처를 만들었다",
          "규칙 수백 개를 컬럼 수백 개로 만들면 대부분 전부 0인 상수 컬럼이 된다",
          "카탈로그 규칙을 개별 컬럼으로 펼치면 1,148개 중 대다수가 전 분자 0이 되어 학습에 기여하지 못한다. "
          "따라서 카탈로그별 적중 규칙 수로 압축하고, 신호가 확실한 두 구조만 이진 플래그로 남겼다. "
          "같은 규칙이 분자 안 여러 곳에 맞아도 1회로 센다. 결과는 outputs/alert_features.csv에 저장했다.")
table(s, ["컬럼", "값", "의미", "0이 아닌 분자"],
      [["brenk_hits", "0 ~ 6", "BRENK 105개 규칙 중 적중 개수", "2,034건 (24.4%)"],
       ["lint_hits", "0 ~ 4", "LINT 57개 규칙 중 적중 개수", "1,918건 (23.0%)"],
       ["pains_hits", "0 ~ 2", "PAINS 480개 규칙 중 적중 개수", "201건 (2.4%)"],
       ["has_aryl_nitro", "0 / 1", "방향족 니트로기 보유 (가장 강한 +신호)", "52건 (0.6%)"],
       ["has_carbamate", "0 / 1", "카바메이트 보유 (가장 강한 −신호)", "318건 (3.8%)"]],
      y=2.4, widths=[2.6, 1.4, 5.5, 2.4], rowh=.44)
box(s, .85, 5.12, 11.75, .6, "독성과의 상관: lint_hits r=−0.071 · has_carbamate r=−0.077 · brenk_hits r=+0.041 · has_aryl_nitro r=+0.038\n개별 상관은 모두 약하다 — 단독으로는 판정에 쓸 수 없다는 뜻", 12, fill=PANEL, space=2)
easy(s, "규칙 1,148개를 컬럼 1,148개로 만들면 거의 전부 0만 들어찬 빈 칸이 됩니다. 그래서 '몇 개 규칙에\n"
        "걸렸나'라는 숫자 하나로 요약하고, 확실한 구조 두 개만 따로 표시해 컬럼 5개로 줄였습니다.")

# 7 ────────────────────────────────────────────────────────────────────
s = slide("검증: 가벼운 모델엔 도움, 지문 모델엔 무효",
          "LightGBM 5-fold 교차검증 · 동일 fold 쌍별 비교",
          "물성 4개만 쓰는 모델에서는 AUC 0.7220에서 0.7427로 올랐고 5개 fold 전부 상승해 p<0.001이다. "
          "지문을 쓰는 모델에서는 0.8804에서 0.8795로 변화가 없다(p=0.163). "
          "ECFP가 동일한 부분구조 정보를 이미 담고 있어 중복이기 때문이다. "
          "중요도에서도 has_aryl_nitro는 2,057개 중 1,537위이고 상위는 clogp, sa_score, qed, MolWt 순이다.")
s.shapes.add_picture(str(OUT / "fig2_auc.png"), Inches(1.37), Inches(2.25), width=Inches(10.6))
box(s, .85, 5.1, 5.75, .6, "물성만 쓰는 모델\n+0.021 (5 fold 전부 상승, p<0.001)", 15, TEAL, bold=True, fill=PANEL)
box(s, 6.9, 5.1, 5.75, .6, "지문 쓰는 모델\n−0.001 (효과 없음, p=0.163)", 15, MUTED, bold=True, fill=PANEL)
easy(s, "만든 컬럼이 실제로 예측에 도움이 되는지 확인했습니다. 간단한 모델에서는 확실히 좋아졌지만,\n"
        "분자 구조를 이미 촘촘히 담은 모델에서는 아무 변화가 없었습니다. 같은 정보가 이미 들어 있던 겁니다.")

# 8 ────────────────────────────────────────────────────────────────────
s = slide("손으로 고르는 대신 데이터에 전수로 물었다",
          "RDKit 디스크립터 199개 중 136개가 유의 (BH 보정 q<0.05) — 1위는 지용성",
          "단변량 AUC로 판별력을 재고 Mann-Whitney 검정에 BH 보정을 적용했다. "
          "MolLogP가 0.663으로 가장 높고, TPSA·수소결합 공여자 수·아마이드 결합 수는 역방향이다. "
          "방향은 일관되게 하나의 축을 가리킨다. 지용성이 높고 극성이 낮은 분자가 독성 쪽이다. "
          "이는 반응성 기전이 아니라 세포 투과성 기전에 해당한다.")
table(s, ["디스크립터", "의미", "단변량 AUC", "독성 평균", "비독성 평균"],
      [["MolLogP", "지용성 (기름에 녹는 정도)", "0.663", "4.21", "3.45"],
       ["TPSA", "극성 표면적", "0.360 (역방향)", "70.2", "85.1"],
       ["NumHDonors", "수소결합 공여자 수", "0.412 (역방향)", "1.14", "1.45"],
       ["NumAmideBonds", "아마이드 결합 수", "0.417 (역방향)", "0.66", "0.93"],
       ["NumAromaticCarbocycles", "방향족 탄소고리 수", "0.579", "1.54", "1.32"]],
      y=2.4, widths=[3.3, 3.5, 2.2, 1.4, 1.5], rowh=.44)
box(s, .85, 5.12, 11.75, .6, "축 하나로 요약하면: 기름에 잘 녹고(logP↑) 극성이 낮은(TPSA↓) 분자가 독성 쪽\n→ 화학적 반응성이 아니라 '세포 안으로 들어가는가'의 문제", 14, TEAL, bold=True, fill=PANEL, space=2)
easy(s, "분자 하나에서 자동으로 계산되는 성질 199가지를 전부 비교했습니다. 독성을 가장 잘 갈라놓은 것은\n"
        "'기름에 잘 녹는 정도'였습니다. 위험한 모양이 있느냐보다 이게 더 중요했습니다.")

# 9 ────────────────────────────────────────────────────────────────────
s = slide("작용기 85종 — 같은 축이 다시 나왔다",
          "독성 쪽은 기름에 녹는 구조, 비독성 쪽은 물에 녹고 전하를 띠는 구조",
          "n>=50, BH 보정 q<0.05만 표시했다. 비독성 쪽 상위가 카복실산 계열과 모르폴린, 설폰아마이드로 "
          "모두 이온화되거나 극성이 큰 그룹이다. 산성 그룹은 생리 pH에서 음전하를 띠어 세포막 통과가 어렵다. "
          "독성 쪽 1위인 티오에터는 +30.5%p이고 상위 3개 골격을 제외해도 477건에서 +27.5%p로 유지된다. "
          "니트로기보다 표본이 10배 크므로 실무적으로 더 쓸 만한 발견이다.")
s.shapes.add_picture(str(OUT / "fig2_funcgroups.png"), Inches(1.37), Inches(2.25), width=Inches(10.6))
box(s, .85, 5.2, 11.75, .55, "티오에터 +30.5%p (n=541) — 상위 3개 골격 제외 후에도 +27.5%p 유지 → 시리즈 하나가 아닌 실제 신호", 13, TEAL, bold=True, fill=PANEL)
easy(s, "독성 쪽에 몰린 구조는 기름에 녹는 것들, 비독성 쪽은 물에 녹고 전기를 띠는 것들이었습니다.\n"
        "물에 녹는 분자는 세포 안으로 못 들어가서 독성이 안 나타나는 것으로 보입니다.")

# 10 ───────────────────────────────────────────────────────────────────
s = slide("조각 전수 마이닝 — 1위는 기전이 아니라 '집안'",
          "Morgan 조각 1,020개 중 437개가 q<0.01 — 그런데 상위는 모두 한 화합물 계열",
          "반지름 0~2 비해시 Morgan 조각을 모두 수집해 60건 이상 등장한 1,020개를 검정했다. "
          "독성 쪽 상위 조각은 전부 SCCCN-triazole-oxazole 계열 하나의 부분이고, 비독성 쪽 상위는 "
          "작은 지방족 조각으로 역시 특정 시리즈다. 예측 성능에는 기여하지만 독성 기전으로 보고하면 틀린다. "
          "조각 마이닝 결과는 반드시 골격 분포와 함께 봐야 한다.")
table(s, ["조각 SMILES", "보유", "독성 비율", "기준선 대비", "실제 정체"],
      [["cc(-c(nn)n(C)c)o", "106", "95.3%", "+50.3%p", "triazole-oxazole 계열"],
       ["cSCCC", "308", "93.5%", "+49.7%p", "같은 계열의 티오에터 연결부"],
       ["cnnc(S)n", "332", "91.9%", "+48.2%p", "같은 계열의 triazole"],
       ["CC(O)CN(C)C", "120", "1.7%", "−44.6%p", "소분자 지방족 시리즈"],
       ["CC(C)O (이소프로판올 조각)", "129", "4.7%", "−41.6%p", "소분자 지방족 시리즈"]],
      y=2.4, widths=[3.9, 1.2, 1.7, 1.9, 3.2], rowh=.44)
box(s, .85, 5.12, 11.75, .6, "데이터가 가장 강하게 지목한 조각 = 독성 기전이 아니라 화합물 계열 식별자\n모델 성능에는 도움이 되지만 '이 구조가 독성을 만든다'로 해석하면 오류", 13, MARK_DOWN, bold=True, fill=PANEL, space=2)
easy(s, "데이터가 가장 강하게 지목한 조각들은 알고 보니 서로 닮은 분자 한 묶음, 즉 '같은 집안'의 표식이었습니다.\n"
        "'이 모양이 독성을 만든다'가 아니라 '이 집안이 독성으로 분류돼 있다'는 뜻이라 해석에 주의가 필요합니다.")

# 11 ───────────────────────────────────────────────────────────────────
s = slide("그래서 성능 수치를 다시 쟀다",
          "Murcko 골격 기준 라벨 쏠림 점검 → 무작위 분할 대신 골격 분할로 재검증",
          "고유 Murcko 골격은 4,160개로 골격당 평균 2.0건이다. 2건 이상인 골격 1,264개가 전체 분자의 65%를 "
          "차지하는데 그 중 63.9%는 라벨이 100% 한쪽이다. 무작위 분할에서는 같은 골격이 학습과 검증에 "
          "함께 들어가 성능이 낙관적으로 나온다. 골격 분할 시 AUC는 0.8795에서 0.8409로 4.4% 떨어진다. "
          "다만 새 골격에서도 0.84가 나오므로 모델이 계열 암기만 하는 것은 아니다. 보고 수치는 0.8409를 쓴다.")
table(s, ["점검 항목", "결과"],
      [["고유 Murcko 골격 수", "4,160개  (골격당 평균 2.0건)"],
       ["2건 이상 골격이 차지하는 분자", "5,453건 (전체의 65%)"],
       ["그 중 라벨이 100% 한쪽인 골격", "808개 / 1,264개 = 63.9%"],
       ["무작위 5-fold AUC (기존 보고 방식)", "0.8795 ± 0.0104"],
       ["골격 분할 5-fold AUC", "0.8409 ± 0.0085   (−4.4%)"]],
      y=2.4, widths=[5.4, 6.5], rowh=.44)
box(s, .85, 5.12, 11.75, .6, "누출은 존재하지만 치명적이지 않다 — 새 골격에서도 0.84\n단, 외부 보고용 성능은 골격 분할 수치를 써야 한다", 13, TEAL, bold=True, fill=PANEL, space=2)
easy(s, "비슷한 분자끼리 묶어보니, 같은 집안 분자들은 정답이 거의 전부 같은 쪽이었습니다. 집안을 학습용과\n"
        "시험용에 나눠 넣으면 시험 점수가 실제보다 좋게 나옵니다. 집안째로 분리해 다시 재니 0.880 → 0.841이 됐습니다.")

# 12 ───────────────────────────────────────────────────────────────────
s = slide("결론과 다음 단계",
          "경보 추가보다 물성 축의 해석과 검증 설계가 더 중요하다",
          "확정된 것은 세 가지다. 첫째, 니트로기 외에 새로 추가할 양의 구조 신호는 거의 없다. "
          "둘째, 이 데이터의 독성 신호는 지용성·투과성 축이 지배하며 clogp가 1위 피처인 이유를 설명한다. "
          "셋째, 조각 마이닝 상위는 계열 식별자이므로 기전으로 해석할 수 없다. "
          "남는 한계는 라벨의 시험 종말점이 미확인이라는 점이다. 종말점을 확인하지 않으면 "
          "투과성 해석도 가설 수준에 머문다. 인과관계와 임상 안전성은 범위 밖이다.")
box(s, .85, 2.3, 11.75, 1.55,
    "확인된 결론\n① 새로 추가할 양(+)의 구조 신호는 사실상 없다 — 경보 피처는 지문 모델에 무효\n"
    "② 독성 신호의 지배축은 지용성·투과성 (MolLogP 1위, 카복실산 −28%p)\n"
    "③ 조각 마이닝 상위는 독성 기전이 아니라 화합물 계열 식별자", 16, TEAL, fill=PANEL)
box(s, .85, 4.05, 11.75, 1.6,
    "다음 단계\n① label의 독성 시험·조건 확인 — 투과성 해석의 전제\n"
    "② 티오에터(n=541)·옥사졸(n=314)·카복실산(n=417)을 골격 분할로 재검증\n"
    "③ 전 성능 보고를 골격 분할 기준으로 교체", 16, fill=PANEL)
easy(s, "요약하면, 위험한 모양을 더 찾는 일은 거의 끝났고 얻은 게 적었습니다. 대신 '기름에 녹는 정도'가\n"
        "핵심이라는 걸 알아냈습니다. 다음 할 일은 이 데이터의 '독성'이 정확히 어떤 시험 결과인지 확인하는 것입니다.")

prs.save(OUT / "구조탐색_확장분석.pptx")
(OUT / "발표자_노트_확장분석.md").write_text(
    "# 구조 경보 확장 분석 — 발표자 노트\n\n" +
    "\n\n".join(f"## {j}. {t}\n\n{n}" for j, (t, n) in enumerate(notes, 1)), encoding="utf-8")
print("Saved", OUT / "구조탐색_확장분석.pptx", "slides", len(prs.slides))
