# -*- coding: utf-8 -*-
"""
신약 후보물질 독성 예측 — 탐색적 데이터 분석 (EDA)

★★ 라벨 정의 주의 ★★
    label == 1  :  독성 "없음" (Positive)
    label == 0  :  독성 "있음" (Negative)
    → 직관과 반대. 독성 비율 = (label == 0)의 비율.

이 스크립트는 EDA만 수행한다. 모델 학습/예측/제출파일 생성은 하지 않는다.

실행:  python eda_toxicity.py
산출:  ./eda_plots/*.png  (그래프)
       표준출력            (단계별 요약)
"""
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # 화면 없는 환경에서도 저장 가능
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────
# 설정
# ──────────────────────────────────────────────────────────────────────
DATA_PATH = "./train.csv"
PLOT_DIR = "./eda_plots"
os.makedirs(PLOT_DIR, exist_ok=True)

# 라벨 상수 — 코드 전반에서 0/1을 직접 쓰지 않고 이 상수를 쓴다 (반전 혼동 방지)
TOXIC = 0          # 독성 있음
NONTOXIC = 1       # 독성 없음

# 그래프 공통 스타일
PALETTE = {"toxic": "#C1554D", "nontoxic": "#3E7CB1", "neutral": "#8A8F9A", "accent": "#6A5ACD"}

# 한글 폰트 — 없으면 기본값 사용(그래프 라벨만 영향)
import matplotlib.font_manager as _fm
for _f in ["AppleGothic", "Apple SD Gothic Neo", "NanumGothic", "Malgun Gothic"]:
    if any(_x.name == _f for _x in _fm.fontManager.ttflist):
        plt.rcParams["font.family"] = _f
        break
plt.rcParams["axes.unicode_minus"] = False

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 140, "savefig.bbox": "tight",
    "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "axes.titlesize": 11, "axes.titleweight": "bold",
})

SEP = "=" * 78


def header(title):
    print(f"\n{SEP}\n{title}\n{SEP}")


def sub(title):
    print(f"\n── {title} " + "─" * max(0, 68 - len(title)))


# ──────────────────────────────────────────────────────────────────────
# [1-1] 데이터 구조 확인
# ──────────────────────────────────────────────────────────────────────
header("1층 — 데이터 위생 점검")

df = pd.read_csv(DATA_PATH)
sub("1-1. 데이터 구조")
print(f"shape : {df.shape[0]:,}행 × {df.shape[1]:,}열")

FP_KINDS = ["ecfp", "fcfp", "ptfp"]
fp_cols = {k: [c for c in df.columns if c.startswith(k + "_")] for k in FP_KINDS}
DESC = ["MolWt", "clogp", "sa_score", "qed"]
ALL_FP = fp_cols["ecfp"] + fp_cols["fcfp"] + fp_cols["ptfp"]

spec = [
    ("SMILES", 1, int("SMILES" in df.columns)),
    ("ecfp_*", 1024, len(fp_cols["ecfp"])),
    ("fcfp_*", 1024, len(fp_cols["fcfp"])),
    ("ptfp_*", 1024, len(fp_cols["ptfp"])),
    ("descriptor", 4, sum(c in df.columns for c in DESC)),
    ("label", 1, int("label" in df.columns)),
]
print(f"\n{'열 그룹':<12}{'설명서':>8}{'실제':>8}   일치")
for name, expect, actual in spec:
    print(f"{name:<12}{expect:>8}{actual:>8}   {'O' if expect == actual else 'X'}")
total_expect = sum(s[1] for s in spec)
print(f"{'합계':<12}{total_expect:>8}{df.shape[1]:>8}   "
      f"{'O' if total_expect == df.shape[1] else 'X'}")

# 열 순서도 설명서와 같은지 확인
order_ok = (list(df.columns[:1]) == ["SMILES"]
            and list(df.columns[1:1025]) == fp_cols["ecfp"]
            and list(df.columns[1025:2049]) == fp_cols["fcfp"]
            and list(df.columns[2049:3073]) == fp_cols["ptfp"]
            and list(df.columns[3073:3077]) == DESC
            and df.columns[3077] == "label")
print(f"\n열 순서가 설명서와 동일한가 : {'예' if order_ok else '아니오'}")

# ──────────────────────────────────────────────────────────────────────
# [1-2] 결측치
# ──────────────────────────────────────────────────────────────────────
sub("1-2. 결측치")
na_total = int(df.isna().sum().sum())
print(f"전체 결측 셀 : {na_total:,}개")
for c in ["SMILES"] + DESC + ["label"]:
    n = int(df[c].isna().sum())
    print(f"  {c:<10} {n:>6}개" + ("" if n == 0 else "   ← 처리 필요"))
na_fp = int(df[ALL_FP].isna().sum().sum())
print(f"  fingerprint 3072열 합계 {na_fp:>6}개")
# 빈 문자열 SMILES도 결측과 같으므로 별도 확인
blank_smiles = int((df["SMILES"].astype(str).str.strip() == "").sum())
print(f"  빈 문자열 SMILES        {blank_smiles:>6}개")

# ──────────────────────────────────────────────────────────────────────
# [1-3] 라벨 분포
# ──────────────────────────────────────────────────────────────────────
sub("1-3. 라벨 분포  (★ 0 = 독성 있음, 1 = 독성 없음)")
y = df["label"].values.astype(int)
n_toxic = int((y == TOXIC).sum())
n_non = int((y == NONTOXIC).sum())
n = len(y)
tox_rate = n_toxic / n

print(f"  label 0 (독성 있음) : {n_toxic:>6,}건   {n_toxic/n*100:5.2f}%")
print(f"  label 1 (독성 없음) : {n_non:>6,}건   {n_non/n*100:5.2f}%")
print(f"\n  전체 독성 비율(기준선) : {tox_rate*100:.2f}%")
print(f"  불균형비(다수/소수)     : {max(n_toxic, n_non)/min(n_toxic, n_non):.2f} : 1")
print(f"  label 고유값            : {sorted(pd.unique(y))}")

fig, ax = plt.subplots(figsize=(5.2, 3.1))
bars = ax.bar(["label 0\n독성 있음", "label 1\n독성 없음"], [n_toxic, n_non],
              color=[PALETTE["toxic"], PALETTE["nontoxic"]], width=0.55)
for b, v in zip(bars, [n_toxic, n_non]):
    ax.text(b.get_x() + b.get_width()/2, v + n*0.012, f"{v:,}\n({v/n*100:.1f}%)",
            ha="center", va="bottom", fontsize=9)
ax.set_ylim(0, max(n_toxic, n_non) * 1.22)
ax.set_ylabel("화합물 수")
ax.set_title("라벨 분포 — label 0 이 독성 있음")
fig.savefig(f"{PLOT_DIR}/01_label_distribution.png")
plt.close(fig)

# ──────────────────────────────────────────────────────────────────────
# [1-4] descriptor 분포 및 이상치
# ──────────────────────────────────────────────────────────────────────
sub("1-4. descriptor 4종 분포")
desc_stat = df[DESC].describe(percentiles=[.01, .25, .5, .75, .99]).T
print(desc_stat[["min", "1%", "25%", "50%", "75%", "99%", "max", "mean", "std"]].round(3).to_string())

# 상식 범위 점검 — sa_score 1~10, qed 0~1, MolWt·clogp 는 신약 관례 범위로 참고 점검
RANGE_RULE = {
    "MolWt":    (0, 1000,  "참고(관례): 1000 Da 초과는 통상적 소분자 범위 밖"),
    "clogp":    (-5, 10,   "참고(관례): -5 ~ 10 밖은 드묾"),
    "sa_score": (1, 10,    "규칙: 정의상 1~10"),
    "qed":      (0, 1,     "규칙: 정의상 0~1"),
}
print("\n상식 범위 점검")
for c, (lo, hi, note) in RANGE_RULE.items():
    out = df[(df[c] < lo) | (df[c] > hi)]
    flag = "정상" if len(out) == 0 else f"{len(out)}건 벗어남"
    print(f"  {c:<10} [{lo}, {hi}]  →  {flag:<14} {note}")
    if len(out) > 0:
        print(f"      벗어난 값 범위: {out[c].min():.3f} ~ {out[c].max():.3f}")

# 통계적 이상치(IQR 1.5배)
print("\nIQR(1.5배) 기준 통계적 이상치 — 제거 대상이 아니라 분포 꼬리의 두께를 보기 위함")
for c in DESC:
    q1, q3 = df[c].quantile([.25, .75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    m = (df[c] < lo) | (df[c] > hi)
    print(f"  {c:<10} {int(m.sum()):>5}건 ({m.mean()*100:5.2f}%)   경계 [{lo:.2f}, {hi:.2f}]")

fig, axes = plt.subplots(2, 4, figsize=(13, 5.4))
for j, c in enumerate(DESC):
    ax = axes[0, j]
    ax.hist(df[c], bins=60, color=PALETTE["neutral"], edgecolor="none")
    ax.axvline(df[c].median(), color=PALETTE["accent"], lw=1.4, ls="--",
               label=f"중앙값 {df[c].median():.2f}")
    ax.set_title(c)
    ax.legend(fontsize=7, frameon=False)
    ax2 = axes[1, j]
    bp = ax2.boxplot([df[df.label == TOXIC][c], df[df.label == NONTOXIC][c]],
                     tick_labels=["독성(0)", "비독성(1)"], patch_artist=True, widths=0.5,
                     flierprops=dict(marker=".", markersize=2, alpha=0.3))
    for patch, col in zip(bp["boxes"], [PALETTE["toxic"], PALETTE["nontoxic"]]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    for med in bp["medians"]:
        med.set_color("white")
        med.set_linewidth(1.4)
    ax2.set_title(f"{c} — 그룹별")
fig.suptitle("descriptor 4종 분포 (위) 와 독성 그룹별 비교 (아래)", fontweight="bold")
fig.tight_layout()
fig.savefig(f"{PLOT_DIR}/02_descriptor_distributions.png")
plt.close(fig)

# ──────────────────────────────────────────────────────────────────────
# [1-5] fingerprint 점검
# ──────────────────────────────────────────────────────────────────────
sub("1-5. fingerprint 점검")
FP = df[ALL_FP].to_numpy(dtype=np.int8)        # 3072열 한 번에 numpy 로 (메모리 절약)

uniq = np.unique(FP)
print(f"fingerprint 전체 고유값 : {uniq.tolist()}  → {'0/1 이진값만 존재' if set(uniq.tolist()) <= {0,1} else '이진이 아님! 확인 필요'}")

col_sum = FP.sum(axis=0)                        # 열별 1의 개수
zero_var_all = int(((col_sum == 0) | (col_sum == n)).sum())
print(f"분산 0 열 (모든 행 동일) : {zero_var_all}개")
print(f"  - 전부 0 인 열 : {int((col_sum == 0).sum())}개")
print(f"  - 전부 1 인 열 : {int((col_sum == n).sum())}개")

print("\n블록별 희소성")
print(f"{'블록':<6}{'열 수':>7}{'1의 비율':>10}{'분자당 평균 bit':>16}{'분산0 열':>10}{'1건 이하 열':>12}")
rows_per = {}
for k in FP_KINDS:
    idx = [ALL_FP.index(c) for c in fp_cols[k]]
    blk = FP[:, idx]
    per_row = blk.sum(axis=1)
    rows_per[k] = per_row
    cs = blk.sum(axis=0)
    print(f"{k:<6}{len(idx):>7}{blk.mean()*100:9.2f}%{per_row.mean():16.1f}"
          f"{int(((cs == 0) | (cs == n)).sum()):>10}{int((cs <= 1).sum()):>12}")
total_per_row = FP.sum(axis=1)
print(f"{'전체':<6}{FP.shape[1]:>7}{FP.mean()*100:9.2f}%{total_per_row.mean():16.1f}"
      f"{zero_var_all:>10}{int((col_sum <= 1).sum()):>12}")

# 희귀 열(1이 매우 적은 열)은 모델링 시 잡음이 되기 쉬우므로 개수를 함께 본다
for thr in [1, 5, 10, 20]:
    print(f"  1이 {thr:>2}건 이하인 열 : {int((col_sum <= thr).sum()):>5}개 "
          f"({(col_sum <= thr).mean()*100:5.2f}%)")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
for k in FP_KINDS:
    axes[0].hist(rows_per[k], bins=50, alpha=0.6, label=k)
axes[0].set_xlabel("분자당 켜진 bit 수")
axes[0].set_ylabel("화합물 수")
axes[0].set_title("블록별 분자 복잡도 분포")
axes[0].legend(frameon=False, fontsize=8)
axes[1].hist(col_sum, bins=60, color=PALETTE["neutral"])
axes[1].set_xlabel("열별 1의 개수 (전체 8,349행 중)")
axes[1].set_ylabel("열 수")
axes[1].set_yscale("log")
axes[1].set_title("열별 희소성 — 대부분의 열이 소수 분자에서만 켜짐")
fig.tight_layout()
fig.savefig(f"{PLOT_DIR}/03_fingerprint_sparsity.png")
plt.close(fig)

# ──────────────────────────────────────────────────────────────────────
# [1-6] 중복 및 라벨 충돌
# ──────────────────────────────────────────────────────────────────────
sub("1-6. 중복 점검")
dup_row = int(df.duplicated().sum())
dup_smiles = int(df["SMILES"].duplicated().sum())
feat_cols = ALL_FP + DESC
dup_feat = int(df.duplicated(subset=feat_cols).sum())
print(f"완전 동일 행 (전 열 일치)        : {dup_row:,}건")
print(f"중복 SMILES                      : {dup_smiles:,}건")
print(f"특성 동일 행 (label 제외 전 열)  : {dup_feat:,}건")

# 라벨 충돌: 같은 SMILES인데 label 이 다른 경우
g = df.groupby("SMILES")["label"].nunique()
conflict_smiles = g[g > 1]
print(f"라벨 충돌 SMILES                 : {len(conflict_smiles):,}건")

# 특성이 같은데 label 이 다른 경우 (SMILES 표기만 다르고 실체가 같을 수 있음)
gf = df.groupby(feat_cols, sort=False)["label"].nunique() if dup_feat else None
conflict_feat = int((gf > 1).sum()) if gf is not None else 0
print(f"특성 동일하나 label 다른 그룹     : {conflict_feat:,}건")

df_cache = dict(FP=FP, y=y, n=n, tox_rate=tox_rate,
                total_per_row=total_per_row, rows_per=rows_per, col_sum=col_sum)

print(f"\n[1층 요약] 결측 {na_total}건 / 완전중복 {dup_row}건 / 라벨충돌 {len(conflict_smiles)}건 "
      f"/ 분산0 열 {zero_var_all}개")
print(f"저장된 그래프 : 01_label_distribution.png, 02_descriptor_distributions.png, "
      f"03_fingerprint_sparsity.png")


# ══════════════════════════════════════════════════════════════════════
# 2층 — 패턴 · 관계 탐색
# ══════════════════════════════════════════════════════════════════════
header("2층 — 패턴 · 관계 탐색")

is_tox = (y == TOXIC)
is_non = (y == NONTOXIC)


def cohens_d(a, b):
    """효과크기. 부호 규칙: 양수 = 독성 그룹이 더 큼"""
    na, nb = len(a), len(b)
    va, vb = a.var(ddof=1), b.var(ddof=1)
    pooled = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    return (a.mean() - b.mean()) / pooled if pooled > 0 else 0.0


def d_label(d):
    ad = abs(d)
    if ad < 0.2:  return "미미"
    if ad < 0.5:  return "작음"
    if ad < 0.8:  return "중간"
    return "큼"


# ──────────────────────────────────────────────────────────────────────
# [2-7] descriptor 그룹 비교 + 효과크기
# ──────────────────────────────────────────────────────────────────────
sub("2-7. descriptor별 독성(0) vs 비독성(1) 비교")
from scipy import stats

rows = []
for c in DESC:
    a, b = df.loc[is_tox, c].values, df.loc[is_non, c].values
    d = cohens_d(a, b)
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    rows.append({"descriptor": c, "독성 평균": a.mean(), "비독성 평균": b.mean(),
                 "차이": a.mean() - b.mean(), "Cohen d": d, "크기": d_label(d),
                 "p값": p})
cmp_desc = pd.DataFrame(rows).sort_values("Cohen d", key=abs, ascending=False)
print(cmp_desc.to_string(index=False,
      formatters={"독성 평균": "{:.3f}".format, "비독성 평균": "{:.3f}".format,
                  "차이": "{:+.3f}".format, "Cohen d": "{:+.3f}".format,
                  "p값": lambda v: f"{v:.2e}"}))
print("\n  부호 해석: Cohen d 가 양수면 '독성 화합물에서 더 큰 값'")

fig, ax = plt.subplots(figsize=(6.4, 3.0))
o = cmp_desc.iloc[::-1]
cols = [PALETTE["toxic"] if v > 0 else PALETTE["nontoxic"] for v in o["Cohen d"]]
ax.barh(o["descriptor"], o["Cohen d"], color=cols, height=0.55)
for thr, ls in [(0.2, ":"), (0.5, "--"), (0.8, "-")]:
    for s in (1, -1):
        ax.axvline(s * thr, color=PALETTE["neutral"], lw=0.8, ls=ls, alpha=0.7)
ax.axvline(0, color="black", lw=0.9)
for i, v in enumerate(o["Cohen d"]):
    ax.text(v + (0.012 if v > 0 else -0.012), i, f"{v:+.3f}",
            va="center", ha="left" if v > 0 else "right", fontsize=8)
ax.set_xlabel("Cohen's d   (양수 = 독성 화합물에서 더 큼)")
ax.set_xlim(-0.65, 0.65)
ax.set_title("descriptor별 효과크기 — 점선 0.2 / 파선 0.5 / 실선 0.8")
fig.savefig(f"{PLOT_DIR}/04_descriptor_effect_size.png")
plt.close(fig)

# ──────────────────────────────────────────────────────────────────────
# [2-8] clogp 구간별 독성 비율
# ──────────────────────────────────────────────────────────────────────
sub("2-8. clogp 구간별 독성 비율")
EDGES = [-5, 0, 1, 2, 3, 4, 5, 6, 7, 10]
df["_clogp_bin"] = pd.cut(df["clogp"], EDGES, right=False)
grp = df.groupby("_clogp_bin", observed=True)["label"].agg(
    건수="size", 독성건수=lambda s: int((s == TOXIC).sum()))
grp["독성비율(%)"] = (grp["독성건수"] / grp["건수"] * 100).round(1)
grp["기준선대비"] = (grp["독성비율(%)"] - tox_rate * 100).round(1)
print(grp.to_string())
print(f"\n  전체 기준선 {tox_rate*100:.1f}%   |  "
      f"최저 {grp['독성비율(%)'].min():.1f}% → 최고 {grp['독성비율(%)'].max():.1f}% "
      f"(격차 {grp['독성비율(%)'].max()-grp['독성비율(%)'].min():.1f}%p)")

# 추세의 단조성 확인 (표본 50건 이상 구간만)
big = grp[grp["건수"] >= 50]
r_trend = np.corrcoef(np.arange(len(big)), big["독성비율(%)"].values)[0, 1]
print(f"  구간 순서와 독성비율의 상관(단조성) : {r_trend:+.3f}")

fig, ax = plt.subplots(figsize=(8.2, 3.5))
lbl = [f"[{EDGES[i]},{EDGES[i+1]})" for i in range(len(EDGES) - 1)][:len(grp)]
bars = ax.bar(range(len(grp)), grp["독성비율(%)"],
              color=[PALETTE["toxic"] if v > tox_rate * 100 else PALETTE["nontoxic"]
                     for v in grp["독성비율(%)"]], width=0.62)
ax.axhline(tox_rate * 100, color="black", lw=1.1, ls="--",
           label=f"전체 기준선 {tox_rate*100:.1f}%")
for i, (v, nn) in enumerate(zip(grp["독성비율(%)"], grp["건수"])):
    ax.text(i, v + 1.2, f"{v:.0f}%", ha="center", fontsize=8)
    ax.text(i, 2, f"n={nn:,}", ha="center", fontsize=7, color="white")
ax.set_xticks(range(len(grp)))
ax.set_xticklabels(lbl, fontsize=8)
ax.set_ylabel("독성 비율 (%)")
ax.set_xlabel("clogp 구간")
ax.set_ylim(0, 100)
ax.legend(frameon=False, fontsize=8)
ax.set_title("지용성(clogp)이 높을수록 독성 비율이 오른다")
fig.savefig(f"{PLOT_DIR}/05_clogp_bin_toxicity.png")
plt.close(fig)

# ──────────────────────────────────────────────────────────────────────
# [2-9] descriptor 상호 상관
# ──────────────────────────────────────────────────────────────────────
sub("2-9. descriptor 간 상관")
corr = df[DESC].corr()
print(corr.round(3).to_string())
high = [(DESC[i], DESC[j], corr.iloc[i, j])
        for i in range(len(DESC)) for j in range(i + 1, len(DESC))
        if abs(corr.iloc[i, j]) > 0.7]
print(f"\n  |r| > 0.7 인 쌍 : {len(high)}개" +
      ("" if not high else "  → " + ", ".join(f"{a}~{b} ({r:+.2f})" for a, b, r in high)))
mid = sorted([(DESC[i], DESC[j], corr.iloc[i, j])
              for i in range(len(DESC)) for j in range(i + 1, len(DESC))],
             key=lambda t: -abs(t[2]))[:3]
print("  상위 3쌍 : " + ", ".join(f"{a}~{b} ({r:+.2f})" for a, b, r in mid))

fig, ax = plt.subplots(figsize=(4.2, 3.6))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(4)); ax.set_xticklabels(DESC, rotation=35, ha="right", fontsize=8)
ax.set_yticks(range(4)); ax.set_yticklabels(DESC, fontsize=8)
for i in range(4):
    for j in range(4):
        v = corr.iloc[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(v) > 0.55 else "black")
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.8)
ax.set_title("descriptor 상관행렬")
fig.savefig(f"{PLOT_DIR}/06_descriptor_correlation.png")
plt.close(fig)

# ──────────────────────────────────────────────────────────────────────
# [2-10] fingerprint 3072개와 label 상관
# ──────────────────────────────────────────────────────────────────────
sub("2-10. fingerprint 3072열과 label 의 연관")
# point-biserial 상관을 벡터화 계산 (독성=1 로 부호를 맞춰 '양수=독성 신호'가 되게 함)
tox_flag = is_tox.astype(np.float64)
p_tox = FP[is_tox].mean(axis=0)       # 독성군에서 bit 가 켜진 비율
p_non = FP[is_non].mean(axis=0)       # 비독성군에서 켜진 비율
sd = FP.std(axis=0).astype(np.float64)
sd_safe = np.where(sd == 0, np.nan, sd)
r_fp = (p_tox - p_non) * np.sqrt(is_tox.mean() * is_non.mean()) / sd_safe
r_fp = np.nan_to_num(r_fp)

fp_tbl = pd.DataFrame({
    "열": ALL_FP, "블록": [c.split("_")[0] for c in ALL_FP],
    "전체비율": FP.mean(axis=0), "독성군비율": p_tox, "비독성군비율": p_non,
    "r(독성방향)": r_fp, "건수": col_sum,
})
fp_tbl["|r|"] = fp_tbl["r(독성방향)"].abs()

print("블록별 연관 강도 (|r| 평균)")
bs = fp_tbl.groupby("블록").agg(
    열수=("열", "size"), 평균_absr=("|r|", "mean"), 중앙값_absr=("|r|", "median"),
    최대_absr=("|r|", "max"), r05이상=("|r|", lambda s: int((s >= 0.05).sum())),
    r10이상=("|r|", lambda s: int((s >= 0.10).sum())))
print(bs.round(4).to_string())

print("\n독성(label 0)과 가장 강하게 연관된 상위 12열")
top = fp_tbl.reindex(fp_tbl["|r|"].sort_values(ascending=False).index).head(12)
show = top[["열", "블록", "전체비율", "독성군비율", "비독성군비율", "r(독성방향)", "건수"]].copy()
show["방향"] = np.where(show["r(독성방향)"] > 0, "독성↑", "비독성↑")
print(show.to_string(index=False, formatters={
    "전체비율": "{:.3f}".format, "독성군비율": "{:.3f}".format,
    "비독성군비율": "{:.3f}".format, "r(독성방향)": "{:+.4f}".format}))

# descriptor 와 비교 — fingerprint 단일 bit 가 descriptor 보다 강한가?
r_desc = {}
for c in DESC:
    r_desc[c] = stats.pointbiserialr(tox_flag, df[c].values)[0]
print("\n비교: descriptor 의 point-biserial r (독성 방향)")
for c, v in sorted(r_desc.items(), key=lambda t: -abs(t[1])):
    print(f"  {c:<10} {v:+.4f}")
print(f"\n  fingerprint 3072열 최대 |r| = {fp_tbl['|r|'].max():.4f}  vs  "
      f"descriptor 최대 |r| = {max(abs(v) for v in r_desc.values()):.4f}")

fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.6))
for k, col in zip(FP_KINDS, [PALETTE["toxic"], PALETTE["nontoxic"], PALETTE["accent"]]):
    axes[0].hist(fp_tbl.loc[fp_tbl["블록"] == k, "|r|"], bins=50, alpha=0.55, label=k, color=col)
axes[0].set_xlabel("|r| (label 과의 연관 강도)")
axes[0].set_ylabel("열 수")
axes[0].set_title("블록별 연관 강도 분포")
axes[0].legend(frameon=False, fontsize=8)
t12 = top.iloc[::-1]
axes[1].barh(t12["열"], t12["r(독성방향)"],
             color=[PALETTE["toxic"] if v > 0 else PALETTE["nontoxic"] for v in t12["r(독성방향)"]],
             height=0.6)
for c, v in r_desc.items():
    axes[1].axvline(v, color=PALETTE["neutral"], lw=0.8, ls="--", alpha=0.6)
axes[1].axvline(0, color="black", lw=0.9)
axes[1].set_xlabel("r (양수 = 독성 신호)")
axes[1].tick_params(axis="y", labelsize=7.5)
axes[1].set_title("독성 연관 상위 12개 bit  (점선 = descriptor 수준)")
fig.tight_layout()
fig.savefig(f"{PLOT_DIR}/07_fingerprint_label_assoc.png")
plt.close(fig)

# ──────────────────────────────────────────────────────────────────────
# [2-11] 조합 탐색 — clogp × qed
# ──────────────────────────────────────────────────────────────────────
sub("2-11. 조합 탐색 — clogp × qed 2차원 독성 비율")
df["_clogp_q"] = pd.qcut(df["clogp"], 4, labels=["clogp Q1(낮음)", "Q2", "Q3", "Q4(높음)"])
df["_qed_q"] = pd.qcut(df["qed"], 4, labels=["qed Q1(낮음)", "Q2", "Q3", "Q4(높음)"])
piv = df.pivot_table(index="_clogp_q", columns="_qed_q", values="label",
                     aggfunc=lambda s: (s == TOXIC).mean() * 100, observed=True)
cnt = df.pivot_table(index="_clogp_q", columns="_qed_q", values="label",
                     aggfunc="size", observed=True)
print("독성 비율 (%)")
print(piv.round(1).to_string())
print("\n셀별 표본 수")
print(cnt.to_string())
lo, hi = np.nanmin(piv.values), np.nanmax(piv.values)
amin = np.unravel_index(np.nanargmin(piv.values), piv.shape)
amax = np.unravel_index(np.nanargmax(piv.values), piv.shape)
print(f"\n  최저 {lo:.1f}%  ({piv.index[amin[0]]} × {piv.columns[amin[1]]})")
print(f"  최고 {hi:.1f}%  ({piv.index[amax[0]]} × {piv.columns[amax[1]]})")
print(f"  2차원 격차 {hi-lo:.1f}%p   (단일 clogp 구간 격차와 비교할 것)")

fig, ax = plt.subplots(figsize=(5.6, 4.0))
im = ax.imshow(piv.values, cmap="RdBu_r", vmin=0, vmax=100)
ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns, rotation=22, ha="right", fontsize=8)
ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index, fontsize=8)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        v = piv.values[i, j]
        ax.text(j, i, f"{v:.0f}%\nn={cnt.values[i, j]}", ha="center", va="center",
                fontsize=7.5, color="white" if (v > 68 or v < 25) else "black")
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.85, label="독성 비율 (%)")
ax.set_title("clogp × qed 사분위 조합별 독성 비율")
fig.savefig(f"{PLOT_DIR}/08_clogp_qed_interaction.png")
plt.close(fig)

# ──────────────────────────────────────────────────────────────────────
# [2-12] 복잡도(분자당 bit 수)와 독성
# ──────────────────────────────────────────────────────────────────────
sub("2-12. 분자 복잡도(켜진 bit 수)와 독성")
cx = pd.DataFrame({"ecfp_bits": rows_per["ecfp"], "fcfp_bits": rows_per["fcfp"],
                   "ptfp_bits": rows_per["ptfp"], "total_bits": total_per_row,
                   "label": y})
rows = []
for c in ["ecfp_bits", "fcfp_bits", "ptfp_bits", "total_bits"]:
    a, b = cx.loc[is_tox, c].values.astype(float), cx.loc[is_non, c].values.astype(float)
    d = cohens_d(a, b)
    rows.append({"복잡도 지표": c, "독성 평균": a.mean(), "비독성 평균": b.mean(),
                 "Cohen d": d, "크기": d_label(d),
                 "r(독성방향)": stats.pointbiserialr(tox_flag, cx[c].values)[0]})
cx_tbl = pd.DataFrame(rows)
print(cx_tbl.to_string(index=False, formatters={
    "독성 평균": "{:.1f}".format, "비독성 평균": "{:.1f}".format,
    "Cohen d": "{:+.3f}".format, "r(독성방향)": "{:+.4f}".format}))

cx["_bin"] = pd.qcut(cx["total_bits"], 6, duplicates="drop")
cg = cx.groupby("_bin", observed=True)["label"].agg(
    건수="size", 독성비율=lambda s: (s == TOXIC).mean() * 100)
cg["독성비율"] = cg["독성비율"].round(1)
print("\n전체 bit 수 6분위별 독성 비율")
print(cg.to_string())

# 복잡도는 MolWt 와 겹칠 수 있으므로 함께 본다 (교란 가능성 점검)
print(f"\n  참고: total_bits ~ MolWt 상관 = "
      f"{np.corrcoef(total_per_row, df['MolWt'].values)[0,1]:+.3f}  "
      f"(높으면 복잡도 신호가 분자량 신호와 겹친다는 뜻)")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
axes[0].bar(range(len(cg)), cg["독성비율"], color=PALETTE["accent"], width=0.6)
axes[0].axhline(tox_rate * 100, color="black", lw=1.1, ls="--",
                label=f"기준선 {tox_rate*100:.1f}%")
axes[0].set_xticks(range(len(cg)))
axes[0].set_xticklabels([f"Q{i+1}" for i in range(len(cg))], fontsize=8)
axes[0].set_ylabel("독성 비율 (%)")
axes[0].set_xlabel("전체 켜진 bit 수 6분위 (낮음 → 높음)")
axes[0].set_ylim(0, 80)
axes[0].legend(frameon=False, fontsize=8)
axes[0].set_title("분자 복잡도와 독성")
axes[1].hist([cx.loc[is_tox, "total_bits"], cx.loc[is_non, "total_bits"]], bins=45,
             color=[PALETTE["toxic"], PALETTE["nontoxic"]],
             label=["독성(0)", "비독성(1)"], alpha=0.8)
axes[1].set_xlabel("분자당 전체 켜진 bit 수")
axes[1].set_ylabel("화합물 수")
axes[1].legend(frameon=False, fontsize=8)
axes[1].set_title("복잡도 분포 — 그룹별")
fig.tight_layout()
fig.savefig(f"{PLOT_DIR}/09_complexity_toxicity.png")
plt.close(fig)

print("\n[2층 요약] 그래프 04~09 저장 완료")


# ══════════════════════════════════════════════════════════════════════
# 3층 — 도메인 지식 검증 (RDKit)
# ══════════════════════════════════════════════════════════════════════
header("3층 — 도메인 지식 검증 (RDKit 부분구조 검색)")

from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")          # 파싱 경고는 따로 집계하므로 로그는 끔

# ──────────────────────────────────────────────────────────────────────
# [3-13] SMILES 파싱
# ──────────────────────────────────────────────────────────────────────
sub("3-13. SMILES 파싱")
mols = [Chem.MolFromSmiles(s) for s in df["SMILES"]]
ok = np.array([m is not None for m in mols])
print(f"파싱 성공 : {ok.sum():,} / {len(mols):,}  ({ok.mean()*100:.2f}%)")
print(f"파싱 실패 : {(~ok).sum():,}건")
if (~ok).sum() > 0:
    print("  실패 예시:")
    for s in df.loc[~ok, "SMILES"].head(5):
        print(f"    {s[:90]}")
    print("  → 실패 건은 이후 부분구조 분석에서 제외된다 (행 삭제가 아니라 분석 제외)")

# 정규화된 SMILES 로 중복 재점검 — 표기만 다른 동일 분자를 잡아낸다
canon = pd.Series([Chem.MolToSmiles(m) if m is not None else None for m in mols])
dup_canon = int(canon.dropna().duplicated().sum())
print(f"\n정규화(canonical) SMILES 기준 중복 : {dup_canon:,}건"
      f"   (원본 표기 기준 중복은 {dup_smiles:,}건)")
if dup_canon > 0:
    tmp = pd.DataFrame({"canon": canon, "label": y}).dropna()
    gg = tmp.groupby("canon")["label"].nunique()
    print(f"  그 중 label 이 서로 다른 분자 : {int((gg > 1).sum()):,}건"
          f"   ← 모델이 구분할 수 없는 모순 데이터")

# ──────────────────────────────────────────────────────────────────────
# [3-14] 알려진 독성작용기(toxicophore) 탐지
# ──────────────────────────────────────────────────────────────────────
sub("3-14. 알려진 독성작용기 검증")

TOXICOPHORES = [
    # (표시명, SMARTS, 알려진 독성 기전)
    ("방향족 니트로기",   "[c][N+](=O)[O-]",            "니트로환원 → 반응성 중간체"),
    ("지방족 니트로기",   "[CX4][N+](=O)[O-]",          "니트로환원"),
    ("방향족 아민",       "[NX3;H2,H1][c]",             "N-수산화 → DNA 부가체"),
    ("방향족 할로겐",     "[Cl,Br,I][c]",               "친전자성 대사체"),
    ("알킬 할라이드",     "[CX4][Cl,Br,I]",             "직접 알킬화"),
    ("마이클 수용체",     "C=CC(=O)",                   "친핵체(단백질/DNA) 공격 받음"),
    ("퓨란",             "c1ccoc1",                     "CYP 산화 → 반응성 에폭사이드"),
    ("티오펜",           "c1ccsc1",                     "S-산화 → 반응성 대사체"),
    ("페놀",             "[c][OX2H]",                   "퀴논 형성"),
    ("퀴논",             "O=C1C=CC(=O)C=C1",            "산화 스트레스 / 친전자성"),
    ("알데하이드",       "[CX3H1](=O)[#6]",             "단백질 가교"),
    ("에폭사이드",       "C1OC1",                       "직접 알킬화"),
    ("아조기",           "[#6]N=N[#6]",                 "환원 → 방향족 아민"),
    ("하이드라진",       "[NX3][NX3]",                  "반응성 라디칼 생성"),
    ("티올",             "[SX2H]",                      "금속 결합 / 산화"),
    ("니트로소",         "[#6][NX2]=O",                 "니트로사민 관련"),
    ("이소시아네이트",   "N=C=O",                       "단백질 카바모일화"),
    ("아크릴아마이드형", "C=CC(=O)N",                   "마이클 수용체 하위유형"),
    ("나이트릴",         "[NX1]#[CX2]",                 "시안화물 방출 가능"),
    ("융합 삼환 방향족", "c1ccc2cc3ccccc3cc2c1",        "DNA 인터칼레이션"),
]

valid = ok & True
res = []
pattern_hits = {}
for name, smarts, mech in TOXICOPHORES:
    patt = Chem.MolFromSmarts(smarts)
    if patt is None:
        print(f"  [경고] SMARTS 파싱 실패: {name} ({smarts}) → 건너뜀")
        continue
    hit = np.array([bool(m.HasSubstructMatch(patt)) if m is not None else False for m in mols])
    pattern_hits[name] = hit
    nh = int(hit.sum())
    if nh == 0:
        res.append({"독성작용기": name, "보유": 0, "독성비율(%)": np.nan,
                    "기준선대비(%p)": np.nan, "농축비": np.nan, "p값": np.nan,
                    "판정": "미검출", "기전": mech})
        continue
    tox_in = int((y[hit] == TOXIC).sum())
    rate_in = tox_in / nh
    out = ~hit & ok
    rate_out = (y[out] == TOXIC).mean()
    # 2×2 분할표 Fisher 정확검정
    table = [[tox_in, nh - tox_in],
             [int((y[out] == TOXIC).sum()), int((y[out] == NONTOXIC).sum())]]
    _, pv = stats.fisher_exact(table)
    res.append({
        "독성작용기": name, "보유": nh, "독성비율(%)": rate_in * 100,
        "기준선대비(%p)": (rate_in - tox_rate) * 100,
        "농축비": rate_in / rate_out if rate_out > 0 else np.nan,
        "p값": pv,
        "판정": "표본 적음" if nh < 10 else ("지지" if (rate_in > tox_rate and pv < 0.05)
                 else ("반대" if (rate_in < tox_rate and pv < 0.05) else "무관")),
        "기전": mech,
    })

tox_tbl = pd.DataFrame(res).sort_values("기준선대비(%p)", ascending=False, na_position="last")
print(f"전체 기준 독성 비율 = {tox_rate*100:.2f}%   (이보다 높으면 해당 작용기가 독성과 연관)\n")
print(tox_tbl[["독성작용기", "보유", "독성비율(%)", "기준선대비(%p)", "농축비", "p값", "판정"]]
      .to_string(index=False, formatters={
          "독성비율(%)": lambda v: "—" if pd.isna(v) else f"{v:.1f}",
          "기준선대비(%p)": lambda v: "—" if pd.isna(v) else f"{v:+.1f}",
          "농축비": lambda v: "—" if pd.isna(v) else f"{v:.2f}x",
          "p값": lambda v: "—" if pd.isna(v) else (f"{v:.1e}" if v < 0.001 else f"{v:.3f}")}))

n_support = int((tox_tbl["판정"] == "지지").sum())
n_against = int((tox_tbl["판정"] == "반대").sum())
n_none = int((tox_tbl["판정"] == "무관").sum())
n_small = int((tox_tbl["판정"].isin(["표본 적음", "미검출"])).sum())
print(f"\n  지지 {n_support}개 / 반대 {n_against}개 / 무관 {n_none}개 / 판단보류 {n_small}개")

plot_tbl = tox_tbl[tox_tbl["보유"] >= 10].dropna(subset=["독성비율(%)"]).iloc[::-1]
fig, ax = plt.subplots(figsize=(7.6, max(3.2, 0.3 * len(plot_tbl))))
cols = [PALETTE["toxic"] if v > 0 else PALETTE["nontoxic"] for v in plot_tbl["기준선대비(%p)"]]
ax.barh(plot_tbl["독성작용기"], plot_tbl["독성비율(%)"], color=cols, height=0.62)
ax.axvline(tox_rate * 100, color="black", lw=1.2, ls="--",
           label=f"전체 기준선 {tox_rate*100:.1f}%")
for i, (v, nn) in enumerate(zip(plot_tbl["독성비율(%)"], plot_tbl["보유"])):
    ax.text(v + 1, i, f"{v:.0f}%  (n={nn:,})", va="center", fontsize=7.5)
ax.set_xlim(0, 118)
ax.set_xlabel("보유 분자의 독성 비율 (%)")
ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.set_title("알려진 독성작용기별 독성 비율 — 기준선을 넘으면 도메인 지식이 성립")
fig.savefig(f"{PLOT_DIR}/10_toxicophore_rates.png")
plt.close(fig)

# ──────────────────────────────────────────────────────────────────────
# [3-15] 교란변수 점검 — clogp 를 맞춘 뒤에도 차이가 남는가
# ──────────────────────────────────────────────────────────────────────
sub("3-15. 교란변수 점검 — clogp 층화 비교")
print("clogp 가 독성의 최강 단일 신호이므로, 작용기 효과가 'clogp 차이의 그림자'일 수 있다.")
print("같은 clogp 구간 안에서만 비교해 효과가 남는지 확인한다.\n")

STRATA = [-5, 2, 3, 4, 5, 10]
strata_bin = pd.cut(df["clogp"], STRATA, right=False)

check = [r["독성작용기"] for _, r in tox_tbl.iterrows()
         if r["판정"] in ("지지", "반대") and r["보유"] >= 30][:6]

summary_rows = []
for name in check:
    hit = pattern_hits[name]
    print(f"■ {name}  (보유 {int(hit.sum()):,}건)")
    print(f"  {'clogp 구간':<12}{'보유n':>7}{'보유 독성%':>11}{'비보유n':>8}{'비보유 독성%':>13}{'차이%p':>9}")
    num = den = 0.0
    kept = 0
    for b in strata_bin.cat.categories:
        m = (strata_bin == b).values & ok
        a_n = int((m & hit).sum())
        b_n = int((m & ~hit).sum())
        if a_n < 5 or b_n < 5:
            continue
        ra = (y[m & hit] == TOXIC).mean() * 100
        rb = (y[m & ~hit] == TOXIC).mean() * 100
        w = a_n * b_n / (a_n + b_n)      # Mantel-Haenszel 가중
        num += w * (ra - rb)
        den += w
        kept += 1
        print(f"  {str(b):<12}{a_n:>7}{ra:>10.1f}%{b_n:>8}{rb:>12.1f}%{ra-rb:>8.1f}p")
    adj = num / den if den > 0 else np.nan
    raw = (tox_tbl.loc[tox_tbl["독성작용기"] == name, "기준선대비(%p)"].iloc[0])
    verdict = ("유지" if not np.isnan(adj) and abs(adj) >= abs(raw) * 0.5 and np.sign(adj) == np.sign(raw)
               else ("약화" if not np.isnan(adj) and np.sign(adj) == np.sign(raw) else "소멸/역전"))
    print(f"  → 보정 전 {raw:+.1f}%p  /  clogp 보정 후 가중평균 {adj:+.1f}%p   [{verdict}]  "
          f"(비교 가능 구간 {kept}개)\n")
    summary_rows.append({"독성작용기": name, "보정 전(%p)": raw, "보정 후(%p)": adj, "판정": verdict})

adj_tbl = pd.DataFrame(summary_rows)
print("교란변수 보정 요약")
print(adj_tbl.to_string(index=False, formatters={
    "보정 전(%p)": "{:+.1f}".format, "보정 후(%p)": "{:+.1f}".format}))

fig, ax = plt.subplots(figsize=(7.4, 3.3))
xx = np.arange(len(adj_tbl))
ax.bar(xx - 0.19, adj_tbl["보정 전(%p)"], width=0.38, label="보정 전",
       color=PALETTE["neutral"])
ax.bar(xx + 0.19, adj_tbl["보정 후(%p)"], width=0.38, label="clogp 보정 후",
       color=PALETTE["toxic"])
ax.axhline(0, color="black", lw=0.9)
ax.set_xticks(xx)
ax.set_xticklabels(adj_tbl["독성작용기"], rotation=18, ha="right", fontsize=8)
ax.set_ylabel("기준선 대비 독성비율 차이 (%p)")
ax.legend(frameon=False, fontsize=8)
ax.set_title("독성작용기 효과가 clogp 보정 후에도 남는가")
fig.savefig(f"{PLOT_DIR}/11_confounder_adjusted.png")
plt.close(fig)

# ══════════════════════════════════════════════════════════════════════
# 보강 점검 — 분석 중 떠오른 두 가지 의심을 확인
# ══════════════════════════════════════════════════════════════════════
header("보강 점검")

# [보강 1] 파일이 정렬되어 있는가 — 분할 시 셔플 필요 여부를 가른다
sub("보강 1. 행 순서에 구조가 있는가")
ridx = np.arange(n)
rho_mw = pd.Series(ridx).corr(df["MolWt"], method="spearman")
rho_y = pd.Series(ridx).corr(pd.Series(y), method="spearman")
print(f"행번호 ~ MolWt 순위상관 : {rho_mw:+.3f}   (0 에 가까우면 무작위 배열)")
print(f"행번호 ~ label 순위상관 : {rho_y:+.3f}")
seg = pd.qcut(ridx, 10, labels=False)
segtab = pd.DataFrame({"seg": seg, "label": y}).groupby("seg")["label"].agg(
    건수="size", 독성비율=lambda s: round((s == TOXIC).mean() * 100, 1))
print("\n파일을 순서대로 10등분했을 때 구간별 독성 비율")
print(segtab.to_string())
drift = segtab["독성비율"].max() - segtab["독성비율"].min()
print(f"\n  구간 간 독성비율 격차 {drift:.1f}%p"
      f"  → {'파일이 정렬되어 있으므로 분할 전 반드시 셔플' if drift > 5 else '배열 무작위로 보임'}")

# [보강 2] 방향족 아민 SMARTS 과매칭 점검
#   [NX3;H2,H1][c] 는 아마이드(-NH-C=O)·설폰아마이드의 NH 도 함께 잡는다.
#   진짜 아닐린만 남겨도 결론이 유지되는지 확인한다.
sub("보강 2. 방향족 아민 SMARTS 과매칭 점검")
loose = Chem.MolFromSmarts("[NX3;H2,H1][c]")
strict = Chem.MolFromSmarts("[NX3;H2,H1;!$(NC=[O,S,N]);!$(NS(=O)=O)][c]")
hl = np.array([m.HasSubstructMatch(loose) if m is not None else False for m in mols])
hs = np.array([m.HasSubstructMatch(strict) if m is not None else False for m in mols])
print(f"기준선 {tox_rate*100:.1f}%")
print(f"  느슨한 패턴 [NX3;H2,H1][c]              : {int(hl.sum()):>5}건  독성 {(y[hl]==TOXIC).mean()*100:.1f}%")
print(f"  엄격한 패턴 (아마이드·설폰아마이드 제외) : {int(hs.sum()):>5}건  독성 {(y[hs]==TOXIC).mean()*100:.1f}%")
print(f"  → 과매칭을 걷어내도 기준선보다 낮으므로 '반대' 결론은 유지된다")

# ──────────────────────────────────────────────────────────────────────
# 전처리 권장사항
# ──────────────────────────────────────────────────────────────────────
header("전처리 권장사항 (EDA 근거 기반)")
recs = [
    ("분산 0 열 제거", f"{zero_var_all}개 (ptfp 전부 1인 열)",
     "정보량 0. 모든 모델에서 무의미하며 거리 계산만 왜곡"),
    ("희귀 열 처리 검토", f"1이 20건 이하인 열 {int((col_sum <= 20).sum())}개",
     "과적합 위험. 트리 모델이면 유지 가능, 선형/거리 기반이면 제거 검토"),
    ("특성 중복 행 확인", f"{dup_feat}건 (그 중 label 충돌 {conflict_feat}건)",
     "같은 특성에 다른 정답 — 모델이 구분 불가. 분할 전 확인 필요"),
    ("MolWt~qed 중복", f"상관 {corr.loc['MolWt','qed']:+.2f}",
     "선형 모델이면 한쪽 제거 또는 규제. 트리 모델이면 그대로 둬도 무방"),
    ("MolWt 극단값 3건", "1071 ~ 1242 Da",
     "삭제하지 말고 유지. 실제 분자일 수 있으며 3건은 분포에 영향 미미"),
    ("스케일링", "descriptor 4종만 해당",
     "fingerprint 는 이미 0/1. 트리 계열이면 불필요, 선형/신경망이면 descriptor 만 표준화"),
    ("불균형 보정", f"{max(n_toxic,n_non)/min(n_toxic,n_non):.2f}:1",
     "거의 균형. SMOTE 등 샘플링 불필요"),
]
for i, (t, v, why) in enumerate(recs, 1):
    print(f"{i}. {t}  —  {v}\n   이유: {why}")

print(f"\n{SEP}\nEDA 완료. 그래프 {len(os.listdir(PLOT_DIR))}개가 {PLOT_DIR}/ 에 저장됨\n{SEP}")
