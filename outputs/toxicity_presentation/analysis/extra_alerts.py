import warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from rdkit import Chem, RDLogger
from rdkit.Chem import FilterCatalog
from scipy.stats import fisher_exact
RDLogger.DisableLog("rdApp.*")

df = pd.read_csv("/Users/rkdgml/workspace/skala-ml/train.csv", usecols=["SMILES","label"])
mols = [Chem.MolFromSmiles(s) for s in df.SMILES]
y = df.label.values
TOXIC = 0   # label 0 = 독성 있음
ok = np.array([m is not None for m in mols])
base = (y[ok]==TOXIC).mean()
print(f"분자 {ok.sum():,}건 / 기준선 독성비율 {base*100:.1f}%\n")

# ── (A) 기존 20개에 없는 추가 구조 경보 ────────────────────────────
EXTRA = [
 ("니트로사민",          "[NX3;!$(NC=O)][NX2]=O",            "α-수산화 → 알킬화 (강력 발암)"),
 ("N-나이트로소우레아",  "O=C([NX3])[NX3][NX2]=O",           "직접 알킬화"),
 ("아지리딘",            "C1CN1",                            "직접 알킬화"),
 ("아지드",              "[NX2]=[NX2+]=[NX1-]",              "반응성/폭발성"),
 ("설폰산 에스터",       "[CX4]OS(=O)(=O)[#6]",              "알킬화 (메실/토실)"),
 ("황산 다이에스터",     "[CX4]OS(=O)(=O)O[CX4]",            "알킬화"),
 ("베타-락탐",           "O=C1[NX3]CC1",                     "아실화 → 과민반응"),
 ("무수물",              "[CX3](=O)O[CX3]=O",                "아실화"),
 ("아실 할라이드",       "[CX3](=O)[Cl,Br,I]",               "아실화"),
 ("카바메이트",          "[NX3][CX3](=O)O[#6]",              "AChE 카바모일화"),
 ("유기인산 에스터",     "[PX4](=[O,S])([O,S])[O,S]",        "AChE 인산화"),
 ("티오우레아",          "[NX3][CX3](=S)[NX3]",              "갑상선/간 독성"),
 ("티오아마이드",        "[NX3][CX3]=S",                     "반응성 S-산화"),
 ("다이설파이드",        "[SX2][SX2]",                       "티올 교환"),
 ("하이드록실아민",      "[NX3;H2,H1][OX2H]",                "메트헤모글로빈/DNA 부가체"),
 ("카테콜",              "[OX2H]c1ccccc1[OX2H]",             "레독스 순환 → 퀴논"),
 ("하이드로퀴논",        "[OX2H]c1ccc([OX2H])cc1",           "레독스 순환 → 퀴논"),
 ("4-아미노페놀형",      "[NX3;H2,H1]c1ccc([OX2H])cc1",      "퀴논이민 (NAPQI형)"),
 ("아세트아닐라이드",    "[CX3](=O)[NX3;H1]c1ccccc1",        "N-수산화/퀴논이민"),
 ("벤조다이옥솔(MDP)",   "c1cc2OCOc2cc1",                    "CYP 기계기반 저해"),
 ("말단 알카인",         "[CX2;H1]#[CX2]",                   "CYP 기계기반 저해"),
 ("비닐 아렌",           "[c]=0",                            "(자리표시)"),
 ("스티렌형",            "[cH0,cH1]C=C",                     "에폭시화"),
 ("삼할로메틸",          "C([F,Cl,Br])([F,Cl,Br])[Cl,Br,I]", "라디칼/간독성 (CCl4형)"),
 ("퍼플루오로알킬",      "C(F)(F)C(F)(F)F",                  "잔류성 (PFAS)"),
 ("4급 암모늄",          "[NX4+]",                           "신경근 차단/막 교란"),
 ("구아니딘",            "[NX3][CX3](=[NX2])[NX3]",          "강염기성 off-target"),
 ("아크리딘/퀴놀린 융합","c1ccc2[n]c3ccccc3cc2c1",            "DNA 인터칼레이션"),
 ("나프탈렌",            "c1ccc2ccccc2c1",                   "에폭시화 → 반응성"),
 ("융합 방향족 3환+",    None,                               "DNA 인터칼레이션 (고리수 기반)"),
 ("할로니트로아렌",      "[Cl,Br,F]c1ccc([N+](=O)[O-])cc1",  "SNAr 알킬화"),
 ("니트로퓨란/니트로티오펜","[$(c1ccoc1),$(c1ccsc1)][N+](=O)[O-]","니트로환원"),
 ("α,β-불포화 설폰",     "C=CS(=O)=O",                       "마이클 수용체 (비닐설폰)"),
 ("퀴논이민",            "O=C1C=CC(=N)C=C1",                 "친전자성"),
 ("에폭사이드(일반)",    "[OX2r3]",                          "직접 알킬화"),
 ("포스핀/포스포르아마이드","[PX3]",                          "알킬화 (사이클로포스파미드형)"),
]

def fused_aromatic3(m):
    ri = m.GetRingInfo()
    arom = [r for r in ri.AtomRings() if all(m.GetAtomWithIdx(i).GetIsAromatic() for i in r)]
    if len(arom) < 3: return False
    # 서로 원자를 공유(융합)하는 방향족 고리 3개 이상이 하나의 덩어리인지
    n=len(arom); seen=set(); 
    adj={i:set() for i in range(n)}
    for i in range(n):
        for j in range(i+1,n):
            if len(set(arom[i])&set(arom[j]))>=2: adj[i].add(j); adj[j].add(i)
    for s in range(n):
        if s in seen: continue
        stack=[s]; comp=set()
        while stack:
            x=stack.pop()
            if x in comp: continue
            comp.add(x); stack += [k for k in adj[x] if k not in comp]
        seen |= comp
        if len(comp)>=3: return True
    return False

def report(rows, title):
    print("="*86); print(title); print("="*86)
    print(f"{'구조':<24}{'보유':>7}{'독성%':>8}{'기준선대비':>11}{'농축비':>8}{'p값':>10}  판정")
    out=[]
    for name, hit, mech in rows:
        nh=int(hit.sum())
        if nh==0: out.append((name,0,None,None,None,None,"미검출",mech)); continue
        tin=int((y[hit]==TOXIC).sum()); rin=tin/nh
        o=~hit & ok; rout=(y[o]==TOXIC).mean()
        tab=[[tin,nh-tin],[int((y[o]==TOXIC).sum()), int(o.sum())-int((y[o]==TOXIC).sum())]]
        p=fisher_exact(tab)[1]
        verdict = "표본적음" if nh<20 else ("지지" if (rin>rout and p<0.05) else ("반대" if (rin<rout and p<0.05) else "무관"))
        out.append((name,nh,rin*100,(rin-rout)*100,rin/rout if rout else np.nan,p,verdict,mech))
    out.sort(key=lambda r:(r[1]==0, -(r[3] or -999)))
    for name,nh,rin,d,er,p,v,mech in out:
        if nh==0: print(f"{name:<24}{nh:>7}{'—':>8}{'—':>11}{'—':>8}{'—':>10}  미검출"); continue
        print(f"{name:<24}{nh:>7}{rin:>8.1f}{d:>+11.1f}{er:>8.2f}{p:>10.2g}  {v}   ({mech})")
    print()
    return out

rows=[]
for name, sm, mech in EXTRA:
    if sm is None:
        hit=np.array([fused_aromatic3(m) if m is not None else False for m in mols]); rows.append((name,hit,mech)); continue
    p=Chem.MolFromSmarts(sm)
    if p is None: print(f"  [SMARTS 실패] {name}"); continue
    hit=np.array([bool(m.HasSubstructMatch(p)) if m is not None else False for m in mols])
    rows.append((name,hit,mech))
A=report(rows, "(A) 기존 20개에 없는 추가 구조 경보 — 직접 큐레이션")

# ── (B) RDKit 내장 경보 카탈로그 ──────────────────────────────────
for cat_name in ["BRENK","NIH","PAINS","CHEMBL_Dundee","CHEMBL_BMS","CHEMBL_SureChEMBL","CHEMBL_Glaxo","CHEMBL_LINT"]:
    params=FilterCatalog.FilterCatalogParams()
    try: params.AddCatalog(getattr(FilterCatalog.FilterCatalogParams.FilterCatalogs, cat_name))
    except Exception as e: print(f"{cat_name}: 사용불가 {e}"); continue
    cat=FilterCatalog.FilterCatalog(params)
    from collections import Counter
    per_alert={}
    any_hit=np.zeros(len(mols),bool)
    for i,m in enumerate(mols):
        if m is None: continue
        ms=cat.GetMatches(m)
        if ms: any_hit[i]=True
        for e in ms:
            per_alert.setdefault(e.GetDescription(), np.zeros(len(mols),bool))[i]=True
    nh=int(any_hit.sum())
    tin=int((y[any_hit]==TOXIC).sum()); o=~any_hit&ok
    rin=tin/nh if nh else float('nan'); rout=(y[o]==TOXIC).mean()
    p=fisher_exact([[tin,nh-tin],[int((y[o]==TOXIC).sum()),int(o.sum())-int((y[o]==TOXIC).sum())]])[1] if nh else float('nan')
    print(f"[{cat_name}] 경보 규칙 {cat.GetNumEntries()}개 / 하나 이상 걸린 분자 {nh:,}건({nh/ok.sum()*100:.1f}%) "
          f"독성 {rin*100:.1f}% (기준선대비 {(rin-rout)*100:+.1f}%p, p={p:.2g})")
    sig=[]
    for a,h in per_alert.items():
        n=int(h.sum())
        if n<30: continue
        t=int((y[h]==TOXIC).sum()); r=t/n; oo=~h&ok; ro=(y[oo]==TOXIC).mean()
        pp=fisher_exact([[t,n-t],[int((y[oo]==TOXIC).sum()),int(oo.sum())-int((y[oo]==TOXIC).sum())]])[1]
        if pp<0.01: sig.append((r-ro,r,n,pp,a))
    sig.sort(reverse=True)
    for d,r,n,pp,a in sig[:8]:
        print(f"    + {a[:46]:<48} n={n:<6} {r*100:5.1f}%  {d*100:+6.1f}%p  p={pp:.1g}")
    for d,r,n,pp,a in sig[-5:][::-1]:
        if d<0: print(f"    - {a[:46]:<48} n={n:<6} {r*100:5.1f}%  {d*100:+6.1f}%p  p={pp:.1g}")
    print()
