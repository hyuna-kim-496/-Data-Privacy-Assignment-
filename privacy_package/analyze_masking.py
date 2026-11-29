"""
결합 블록 × 마스킹 방법별 분석 효과(이윤 등) 정리 스크립트
사용법: python analyze_masking.py result.csv [출력폴더]
"""
import sys
import os 
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# ---------- 설정 ----------
CSV = pd.read_csv('result.csv')
OUT = sys.argv[2] if len(sys.argv) > 2 else "out"
os.makedirs(OUT, exist_ok=True)

for f in font_manager.findSystemFonts():          # 한글 폰트
    if "NotoSansCJK" in f or "NanumGothic" in f or "malgun" in f.lower() or "AppleGothic" in f:
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

BLOCK_ORDER = ["개인정보", "신용정보", "캠페인", "개인정보+신용정보", "개인정보+캠페인",
               "신용정보+캠페인", "개인정보+신용정보+캠페인"]
METRICS = ["dProfit", "profit_change_rate", "top20_change_rate", "dPRAUC", "auc"]

df = CSV.copy()
df["preserve"] = pd.to_numeric(df["preserve"], errors="coerce")
df["cond"] = df["method"] + "_L" + df["level"].astype(str)          # 예: 일반화_L2
# 수익 포착률: 전원 발송(call_all) 대비 oracle까지의 갭 중 몇 %를 메웠는가
df["capture"] = (df["profit"] - df["call_all"]) / (df["oracle"] - df["call_all"])

exp = df[df["blocks"] != "(없음)"].copy()

# ---------- 1. 조건별 seed 평균 ± 표준편차 ----------
summary = (exp.groupby(["blocks", "method", "level"])
              .agg(n=("seed", "count"),
                   dProfit_mean=("dProfit", "mean"), dProfit_std=("dProfit", "std"),
                   profit_rate_mean=("profit_change_rate", "mean"),
                   top20_rate_mean=("top20_change_rate", "mean"),
                   dPRAUC_mean=("dPRAUC", "mean"),
                   auc_mean=("auc", "mean"),
                   capture_mean=("capture", "mean"),
                   preserve=("preserve", "mean"),
                   win_rate=("dProfit", lambda x: (x > 0).mean()))
              .reset_index())
summary["blocks"] = pd.Categorical(summary["blocks"], BLOCK_ORDER, ordered=True)
summary = summary.sort_values(["blocks", "method", "level"])
summary.to_csv(f"{OUT}/1_condition_summary.csv", index=False, encoding="utf-8-sig")

# ---------- 2. 결합 효과: 원본 결합 시 baseline 대비 ----------
raw = exp[exp["method"] == "원본"]
join_effect = (raw.groupby("blocks")[["dProfit", "profit_change_rate", "top20_change_rate", "dPRAUC"]]
                  .agg(["mean", "std"]))
join_effect = join_effect.reindex(BLOCK_ORDER)
join_effect.to_csv(f"{OUT}/2_join_effect_raw.csv", encoding="utf-8-sig")

# ---------- 3. 마스킹 비용: 같은 seed·같은 블록의 원본 대비 손실 ----------
raw_key = raw.set_index(["seed", "blocks"])[["profit", "profit_top20", "prauc"]]
masked = exp[exp["method"] != "원본"].join(raw_key, on=["seed", "blocks"], rsuffix="_raw")
masked["mask_cost_profit"] = masked["profit"] - masked["profit_raw"]
masked["mask_cost_top20"] = masked["profit_top20"] - masked["profit_top20_raw"]
masked["mask_cost_prauc"] = masked["prauc"] - masked["prauc_raw"]
# 결합 이득 중 얼마나 남았는가 (원본 결합 이득 대비)
mask_cost = (masked.groupby(["method", "level"])
                   .agg(mask_cost_profit=("mask_cost_profit", "mean"),
                        mask_cost_top20=("mask_cost_top20", "mean"),
                        mask_cost_prauc=("mask_cost_prauc", "mean"),
                        preserve=("preserve", "mean"))
                   .reset_index())
mask_cost.to_csv(f"{OUT}/3_masking_cost_vs_raw.csv", index=False, encoding="utf-8-sig")

# ---------- 4. 간단 회귀: dProfit ~ 블록 포함여부 + 방법×레벨 + seed 고정효과 ----------
X = pd.DataFrame({
    "has_개인": exp["blocks"].str.contains("개인정보").astype(float),
    "has_신용": exp["blocks"].str.contains("신용정보").astype(float),
    "has_캠페인": exp["blocks"].str.contains("캠페인").astype(float),
})
X = X.join(pd.get_dummies(exp["cond"], dtype=float).drop(columns="원본_L0"))   # 기준 = 원본
X = X.join(pd.get_dummies(exp["seed"], prefix="seed", dtype=float).drop(columns="seed_0"))
X.insert(0, "const", 1.0)
y = exp["dProfit"].values
beta, *_ = np.linalg.lstsq(X.values, y, rcond=None)
resid = y - X.values @ beta
dof = len(y) - X.shape[1]
se = np.sqrt(np.diag(resid @ resid / dof * np.linalg.pinv(X.values.T @ X.values)))
reg = pd.DataFrame({"coef": beta, "se": se, "t": beta / se}, index=X.columns)
reg.to_csv(f"{OUT}/4_regression_dProfit.csv", encoding="utf-8-sig")

# ---------- 5. 데이터 점검 ----------
checks = []
dup = summary[(summary["method"] == "일반화") & (summary["preserve"] == 1)]
for _, r in dup.iterrows():
    checks.append(f"[주의] {r['blocks']} 일반화 L{r['level']}: preserve=1 → 원본과 동일(일반화가 적용 안 됨)")
z = summary[(summary["preserve"] == 0)]
for _, r in z.iterrows():
    checks.append(f"[주의] {r['blocks']} {r['method']} L{r['level']}: preserve=0인데 dProfit={r['dProfit_mean']:.1f}")
base = df[df["blocks"] == "(없음)"][["seed", "profit"]]
checks.append("baseline profit by seed: " + ", ".join(f"seed{s}={p:.0f}" for s, p in base.values))
with open(f"{OUT}/5_checks.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(checks))

# ---------- 그림 ----------
# (a) 히트맵: 블록 × 조건의 평균 dProfit
pv = summary.pivot_table(index="blocks", columns=["method", "level"], values="dProfit_mean", observed=True)
pv = pv.reindex(BLOCK_ORDER)
fig, ax = plt.subplots(figsize=(13, 5))
lim = np.nanmax(np.abs(pv.values))
im = ax.imshow(pv.values, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
ax.set_xticks(range(pv.shape[1]), [f"{m}\nL{l}" for m, l in pv.columns], fontsize=8)
ax.set_yticks(range(pv.shape[0]), pv.index)
for i in range(pv.shape[0]):
    for j in range(pv.shape[1]):
        v = pv.values[i, j]
        if not np.isnan(v):
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, ax=ax, label="baseline 대비 이윤 변화 (3 seed 평균)")
ax.set_title("결합 블록 × 마스킹 방법별 이윤 변화")
fig.tight_layout(); fig.savefig(f"{OUT}/fig1_heatmap_dProfit.png", dpi=150); plt.close(fig)

# (b) 프라이버시-효용 트레이드오프: preserve vs 마스킹 비용
fig, ax = plt.subplots(figsize=(7, 5))
colors = {"일반화": "tab:blue", "교란(DP형)": "tab:orange", "셀억제": "tab:green"}
for m, g in masked.groupby("method"):
    gg = g.groupby(["blocks", "level"]).agg(preserve=("preserve", "mean"),
                                             cost=("mask_cost_profit", "mean")).reset_index()
    ax.scatter(gg["preserve"], gg["cost"], c=colors.get(m), label=m, alpha=.75,
               s=20 + 30 * gg["level"])
ax.axhline(0, color="gray", lw=.8)
ax.set_xlabel("preserve (정보 보존율, 낮을수록 강한 보호)")
ax.set_ylabel("원본 결합 대비 이윤 변화")
ax.set_title("마스킹 강도 vs 이윤 손실 (점 크기 = level)")
ax.legend(); fig.tight_layout(); fig.savefig(f"{OUT}/fig2_tradeoff.png", dpi=150); plt.close(fig)

# (c) 방법×레벨별 마스킹 비용 막대
fig, ax = plt.subplots(figsize=(7, 4))
mc = mask_cost.copy(); mc["lab"] = mc["method"] + " L" + mc["level"].astype(str)
ax.bar(mc["lab"], mc["mask_cost_profit"], color=[colors[m] for m in mc["method"]])
ax.axhline(0, color="gray", lw=.8)
ax.set_ylabel("원본 결합 대비 평균 이윤 변화"); ax.tick_params(axis="x", rotation=45)
ax.set_title("마스킹 방법·강도별 평균 비용")
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_mask_cost.png", dpi=150); plt.close(fig)

# ---------- 콘솔 요약 ----------
pd.set_option("display.width", 200, "display.max_columns", 20)
print("\n=== 원본 결합 효과 (baseline 대비) ===")
print(join_effect.round(3))
print("\n=== 마스킹 비용 (같은 seed·블록 원본 대비) ===")
print(mask_cost.round(3))
print("\n=== 회귀: dProfit ~ 블록포함 + 방법×레벨 + seed FE ===")
print(reg.drop(index=[c for c in reg.index if c.startswith("seed_")]).round(2))
print("\n=== 상위 10 조건 (평균 dProfit) ===")
print(summary.sort_values("dProfit_mean", ascending=False)
             .head(10)[["blocks", "method", "level", "dProfit_mean", "dProfit_std", "win_rate", "preserve"]]
             .round(3).to_string(index=False))
print("\n=== 점검 ===\n" + "\n".join(checks))
