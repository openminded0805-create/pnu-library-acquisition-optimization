"""
부산대학교 도서관(메인) × 도서관정보나루 전국 20대(벤치마크)
실제 데이터 전처리, 비교 EDA, 수서 최적화(Gap & IPA), 예측 모델링, 오프라인 백테스팅 및 시각화 통합 파이프라인
"""
import os
import re
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold, cross_val_score, KFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import roc_auc_score, average_precision_score, mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings("ignore")

# 한글 폰트 & 부산대 컬러 팔레트
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["svg.fonttype"] = "none"

PNU_NAVY = "#002B5C"
PNU_BLUE = "#005BAC"
PNU_LIGHT_BLUE = "#3B82F6"
PNU_GREEN = "#00843D"
PNU_EMERALD = "#10B981"
PNU_SLATE = "#64748B"

sns.set_theme(style="whitegrid", rc={
    "font.family": "Malgun Gothic",
    "axes.unicode_minus": False,
    "grid.linestyle": "--",
    "grid.alpha": 0.6,
})

RAW_NAT = os.path.join("data", "raw", "national")
RAW_PNU = os.path.join("data", "raw", "pnu")
PROC_DIR = os.path.join("data", "processed")
FIG_DIR = os.path.join("outputs", "figures")
TBL_DIR = os.path.join("outputs", "tables")
for d in (PROC_DIR, FIG_DIR, TBL_DIR):
    os.makedirs(d, exist_ok=True)

KDC_LABELS = {
    0: "000 총류/IT",
    1: "100 철학/심리",
    2: "200 종교",
    3: "300 사회과학",
    4: "400 자연과학",
    5: "500 기술과학",
    6: "600 예술",
    7: "700 언어",
    8: "800 문학",
    9: "900 역사",
}

# DDC 대분류 -> KDC 대분류 표준 변환 맵 (400/500/600/700 체계 차이 보정)
DDC_TO_KDC = {
    0: 0,  # 총류/컴퓨터
    1: 1,  # 철학/심리
    2: 2,  # 종교
    3: 3,  # 사회과학
    4: 7,  # DDC 400 언어 -> KDC 700 언어
    5: 4,  # DDC 500 자연과학 -> KDC 400 자연과학
    6: 5,  # DDC 600 기술과학(공학/의학/경영) -> KDC 500 기술과학
    7: 6,  # DDC 700 예술 -> KDC 600 예술
    8: 8,  # 문학
    9: 9,  # 역사
}


def extract_first_digit(code) -> float:
    if pd.isna(code):
        return np.nan
    m = re.search(r"(\d)", str(code).strip())
    return int(m.group(1)) if m else np.nan


def clean_isbn(val) -> str:
    if pd.isna(val):
        return ""
    s = str(val).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return re.sub(r"\D", "", s)


def clean_int(val) -> float:
    if pd.isna(val):
        return np.nan
    s = re.sub(r"[^\d.]", "", str(val))
    return float(s) if s else np.nan


def parse_year(val) -> float:
    if pd.isna(val):
        return np.nan
    m = re.findall(r"(19\d{2}|20\d{2})", str(val))
    if not m:
        return np.nan
    yr = int(m[-1])
    return yr if 1900 <= yr <= 2026 else np.nan


def load_and_preprocess():
    print("=" * 72)
    print("STEP 1. 실제 데이터 로드 및 KDC 표준화 전처리")
    print("=" * 72)

    # 1) 전국 20대 (2026, 2025), 전국 전체 (2026), 월별 20대
    nat_20s_26 = pd.read_csv(os.path.join(RAW_NAT, "nat_popular_20s_2026.csv"), dtype=str)
    nat_20s_25 = pd.read_csv(os.path.join(RAW_NAT, "nat_popular_20s_2025.csv"), dtype=str)
    nat_all_26 = pd.read_csv(os.path.join(RAW_NAT, "nat_popular_all_2026.csv"), dtype=str)
    nat_monthly = pd.read_csv(os.path.join(RAW_NAT, "nat_popular_20s_monthly.csv"), dtype=str)

    for df in (nat_20s_26, nat_20s_25, nat_all_26, nat_monthly):
        df["isbn13"] = df["ISBN"].apply(clean_isbn)
        df["rank"] = df["순위"].apply(clean_int)
        df["loan_cnt"] = df["대출건수"].apply(clean_int)
        df["pub_year"] = df["출판년도"].apply(parse_year)
        df["book_age"] = 2026 - df["pub_year"]
        df["kdc_major"] = df["KDC"].apply(extract_first_digit)
        df["kdc_name"] = df["kdc_major"].map(KDC_LABELS)

    # 2) 부산대학교 도서관 인기대출도서 (946권)
    pnu_pop = pd.read_csv(os.path.join(RAW_PNU, "pnu_popular_loans_raw.csv"), dtype=str)
    for col in ("charge_cnt_total", "pub_year", "price_krw", "total_copies", "charged_copies", "available_copies", "hold_count", "utilization_rate"):
        pnu_pop[col] = pd.to_numeric(pnu_pop[col], errors="coerce")
    pnu_pop["isbn13"] = pnu_pop["isbn"].apply(clean_isbn)
    pnu_pop["book_age"] = 2026 - pnu_pop["pub_year"]

    # 부산대 도서 분류 -> KDC 표준 매핑:
    # (1) MARC 056(KDC)가 있으면 그대로 사용, (2) 없으면 MARC 082(DDC) 또는 청구기호(DDC)를 DDC_TO_KDC로 변환
    def map_pnu_to_kdc(row):
        kdc_d = extract_first_digit(row.get("kdc"))
        if not pd.isna(kdc_d):
            return int(kdc_d)
        # item_classno / ddc / local_class (부산대 청구기호는 DDC 기반, 단 문학 811.36 등도 800대라 동일)
        for col in ("ddc", "item_classno", "local_class"):
            d = extract_first_digit(row.get(col))
            if not pd.isna(d):
                return DDC_TO_KDC[int(d)]
        return np.nan

    pnu_pop["kdc_major"] = pnu_pop.apply(map_pnu_to_kdc, axis=1)
    pnu_pop["kdc_name"] = pnu_pop["kdc_major"].map(KDC_LABELS)

    # 전국 20대(2026, 2025) 대출 실적 매칭 (ISBN13 기준)
    nat26_map = nat_20s_26.groupby("isbn13").agg(nat26_loan=("loan_cnt", "max"), nat26_rank=("rank", "min")).reset_index()
    nat25_map = nat_20s_25.groupby("isbn13").agg(nat25_loan=("loan_cnt", "max"), nat25_rank=("rank", "min")).reset_index()
    pnu_pop = pnu_pop.merge(nat26_map, on="isbn13", how="left").merge(nat25_map, on="isbn13", how="left")
    pnu_pop["in_nat_20s_2026"] = pnu_pop["nat26_loan"].notna().astype(int)
    pnu_pop["in_nat_20s_2025"] = pnu_pop["nat25_loan"].notna().astype(int)
    pnu_pop["nat26_loan"] = pnu_pop["nat26_loan"].fillna(0)
    pnu_pop["nat25_loan"] = pnu_pop["nat25_loan"].fillna(0)
    pnu_pop["loans_per_copy"] = np.where(pnu_pop["total_copies"] > 0, pnu_pop["charge_cnt_total"] / pnu_pop["total_copies"], np.nan)

    # 3) 부산대 전체 장서 현황 (DDC -> KDC 변환)
    pnu_hold_ddc = pd.read_csv(os.path.join(RAW_PNU, "pnu_holdings_ddc_raw.csv"))
    pnu_hold_ddc["kdc_major"] = pnu_hold_ddc["ddc_major"].map(DDC_TO_KDC)
    pnu_hold_kdc = pnu_hold_ddc.groupby("kdc_major", as_index=False)["holdings_count"].sum()
    pnu_hold_kdc["kdc_name"] = pnu_hold_kdc["kdc_major"].map(KDC_LABELS)
    pnu_hold_kdc["pnu_holdings_pct"] = (pnu_hold_kdc["holdings_count"] / pnu_hold_kdc["holdings_count"].sum() * 100).round(2)

    # 4) 전국 20대 TOP 300 × 부산대 실시간 소장/복본/예약 교차검증 데이터
    unmet = pd.read_csv(os.path.join(RAW_PNU, "pnu_unmet_demand_check.csv"))
    unmet["isbn13"] = unmet["isbn13"].apply(clean_isbn)
    unmet["kdc_major"] = unmet["kdc_code"].apply(extract_first_digit)
    unmet["kdc_name"] = unmet["kdc_major"].map(KDC_LABELS)
    unmet["pub_year_num"] = unmet["pub_year"].apply(parse_year)
    unmet["book_age"] = 2026 - unmet["pub_year_num"]

    # 정제 데이터 저장
    pnu_pop.to_csv(os.path.join(PROC_DIR, "pnu_popular_clean.csv"), index=False, encoding="utf-8-sig")
    nat_20s_26.to_csv(os.path.join(PROC_DIR, "nat_20s_2026_clean.csv"), index=False, encoding="utf-8-sig")

    print(f"  ✓ 부산대 인기대출 정제 완료: {len(pnu_pop)}권 (KDC 매핑률: {pnu_pop['kdc_major'].notna().mean()*100:.1f}%)")
    print(f"  ✓ 전국 20대 2026 정제 완료: {len(nat_20s_26)}권 (총 대출건수 합: {nat_20s_26['loan_cnt'].sum():,.0f}건)")
    print(f"  ✓ 부산대 전체 단행본 장서(KDC 표준화): {pnu_hold_kdc['holdings_count'].sum():,}종")
    print(f"  ✓ 전국 20대 TOP {len(unmet)} 부산대 교차검증 데이터 로드 완료")

    return nat_20s_26, nat_20s_25, nat_all_26, nat_monthly, pnu_pop, pnu_hold_kdc, unmet


def analyze_kdc_gap_and_ipa(nat_20s_26, nat_all_26, pnu_pop, pnu_hold_kdc):
    print("\n" + "=" * 72)
    print("STEP 2. KDC 주제별 비교 분석, 수서 불균형 지수(Gap) 및 IPA 4분면")
    print("=" * 72)

    # KDC 대분류별 대출 비중 계산 (대출건수 가중)
    pnu_kdc = pnu_pop.groupby("kdc_major")["charge_cnt_total"].sum().reindex(range(10), fill_value=0)
    pnu_kdc_pct = (pnu_kdc / pnu_kdc.sum() * 100).round(2)

    nat20_kdc = nat_20s_26.groupby("kdc_major")["loan_cnt"].sum().reindex(range(10), fill_value=0)
    nat20_kdc_pct = (nat20_kdc / nat20_kdc.sum() * 100).round(2)

    natall_kdc = nat_all_26.groupby("kdc_major")["loan_cnt"].sum().reindex(range(10), fill_value=0)
    natall_kdc_pct = (natall_kdc / natall_kdc.sum() * 100).round(2)

    df_gap = pnu_hold_kdc[["kdc_major", "kdc_name", "holdings_count", "pnu_holdings_pct"]].copy()
    df_gap["pnu_loan_sum"] = df_gap["kdc_major"].map(pnu_kdc).astype(int)
    df_gap["pnu_loan_pct"] = df_gap["kdc_major"].map(pnu_kdc_pct)
    df_gap["nat_20s_pct"] = df_gap["kdc_major"].map(nat20_kdc_pct)
    df_gap["nat_all_pct"] = df_gap["kdc_major"].map(natall_kdc_pct)

    # 핵심 지표: 수서 불균형 지수 (Gap = 부산대 대출 비중 - 부산대 장서 비중)
    df_gap["gap_pnu_pp"] = (df_gap["pnu_loan_pct"] - df_gap["pnu_holdings_pct"]).round(2)
    df_gap["turnover_index"] = (df_gap["pnu_loan_pct"] / df_gap["pnu_holdings_pct"]).round(2)
    # 20대 트렌드 가중 통합 수요 비중 (부산대 80% + 전국 20대 20%)
    df_gap["blended_demand_pct"] = (0.8 * df_gap["pnu_loan_pct"] + 0.2 * df_gap["nat_20s_pct"]).round(2)
    df_gap["gap_blended_pp"] = (df_gap["blended_demand_pct"] - df_gap["pnu_holdings_pct"]).round(2)

    # IPA 4분면 분류 (평균 10.0% 기준)
    x_med = 10.0
    y_med = 10.0
    def assign_ipa(r):
        if r["pnu_holdings_pct"] < x_med and r["blended_demand_pct"] >= y_med:
            return "2사분면: 최우선 수서 확충"
        elif r["pnu_holdings_pct"] >= x_med and r["blended_demand_pct"] >= y_med:
            return "1사분면: 집중 유지"
        elif r["pnu_holdings_pct"] >= x_med and r["blended_demand_pct"] < y_med:
            return "4사분면: 과잉 수서(비중 축소)"
        else:
            return "3사분면: 선별 수서"

    df_gap["ipa_quadrant"] = df_gap.apply(assign_ipa, axis=1)

    # 차년도 권장 수서 배분율(%) 제안: 기존 장서비중 + 0.5 * gap_blended (하한 1.5%, 정규화)
    raw_rec = np.clip(df_gap["pnu_holdings_pct"] + 0.6 * df_gap["gap_blended_pp"], 1.5, None)
    df_gap["recommended_budget_pct"] = (raw_rec / raw_rec.sum() * 100).round(2)

    df_gap.to_csv(os.path.join(PROC_DIR, "kdc_supply_demand_real.csv"), index=False, encoding="utf-8-sig")
    df_gap.to_csv(os.path.join(TBL_DIR, "kdc_budget_reallocation_real.csv"), index=False, encoding="utf-8-sig")

    print(df_gap[["kdc_name", "pnu_holdings_pct", "pnu_loan_pct", "nat_20s_pct", "gap_pnu_pp", "gap_blended_pp", "recommended_budget_pct", "ipa_quadrant"]].to_string(index=False))

    # --- 시각화 1: KDC 주제별 4-way 비교 ---
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=160)
    plot_df = df_gap.melt(
        id_vars=["kdc_name"],
        value_vars=["pnu_holdings_pct", "pnu_loan_pct", "nat_20s_pct"],
        var_name="구분", value_name="비중(%)"
    )
    label_map = {
        "pnu_holdings_pct": "부산대 전체 장서 비중 (공급)",
        "pnu_loan_pct": "부산대 인기대출 비중 (학내 수요)",
        "nat_20s_pct": "전국 20대 인기대출 비중 (외부 벤치마크)",
    }
    plot_df["구분"] = plot_df["구분"].map(label_map)
    sns.barplot(
        data=plot_df, x="kdc_name", y="비중(%)", hue="구분",
        palette=[PNU_SLATE, PNU_GREEN, PNU_BLUE], ax=ax, alpha=0.92
    )
    ax.set_title("[실제 데이터] KDC 10대 주제별 비중 비교: 부산대 장서(공급) vs 부산대 대출 vs 전국 20대", fontsize=13.5, fontweight="bold", color=PNU_NAVY, pad=14)
    ax.set_xlabel("")
    ax.set_ylabel("점유율 (%)", fontsize=11, fontweight="bold", color=PNU_NAVY)
    plt.xticks(rotation=20, fontsize=9.5)
    ax.legend(frameon=True, facecolor="#F8FAFC", fontsize=9.5)
    sns.despine(top=True, right=True)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "real_01_kdc_comparison.png"), dpi=180)
    fig.savefig(os.path.join(FIG_DIR, "real_01_kdc_comparison.svg"), format="svg", transparent=True)
    plt.close(fig)

    # --- 시각화 2: 실제 Gap 발산 차트 & IPA 4분면 매트릭스 ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)

    # Left: Diverging Gap Bar
    g_sorted = df_gap.sort_values("gap_blended_pp", ascending=True)
    colors = [PNU_GREEN if v > 0 else "#94A3B8" for v in g_sorted["gap_blended_pp"]]
    axes[0].barh(g_sorted["kdc_name"], g_sorted["gap_blended_pp"], color=colors, height=0.65)
    axes[0].axvline(0, color=PNU_NAVY, linewidth=1.5)
    for i, (_, r) in enumerate(g_sorted.iterrows()):
        v = r["gap_blended_pp"]
        axes[0].text(v + (0.4 if v >= 0 else -0.4), i, f"{v:+.1f}%p", va="center", ha="left" if v >= 0 else "right", fontsize=9, fontweight="bold", color=PNU_NAVY)
    axes[0].set_title("수서 불균형 지수 (통합 수요% - 부산대 장서%)", fontsize=12.5, fontweight="bold", color=PNU_NAVY)
    axes[0].set_xlabel("Gap (%p)  [+: 과소수서/증액  |  -: 과잉수서/축소]", fontsize=10, fontweight="bold")
    axes[0].set_xlim(g_sorted["gap_blended_pp"].min() - 4, g_sorted["gap_blended_pp"].max() + 5)
    sns.despine(ax=axes[0], top=True, right=True)

    # Right: IPA 4-Quadrant Scatter
    ipa_palette = {
        "2사분면: 최우선 수서 확충": PNU_GREEN,
        "1사분면: 집중 유지": PNU_BLUE,
        "3사분면: 선별 수서": "#64748B",
        "4사분면: 과잉 수서(비중 축소)": "#94A3B8",
    }
    sns.scatterplot(
        data=df_gap, x="pnu_holdings_pct", y="blended_demand_pct",
        hue="ipa_quadrant", size="turnover_index", sizes=(140, 460),
        palette=ipa_palette, edgecolor=PNU_NAVY, linewidth=1.3, ax=axes[1]
    )
    axes[1].axvline(10.0, color=PNU_NAVY, linestyle="--", alpha=0.6)
    axes[1].axhline(10.0, color=PNU_NAVY, linestyle="--", alpha=0.6)
    for _, r in df_gap.iterrows():
        axes[1].text(r["pnu_holdings_pct"] + 0.4, r["blended_demand_pct"] + 0.4, r["kdc_name"], fontsize=8.5, fontweight="bold", color="#1E293B")
    axes[1].set_title("IPA 4분면 수서 포트폴리오 (실제 부산대 장서 vs 통합수요)", fontsize=12.5, fontweight="bold", color=PNU_NAVY)
    axes[1].set_xlabel("부산대 현재 장서 보유 비중 (%)", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("통합 대출 수요 비중 (%)", fontsize=10, fontweight="bold")
    axes[1].legend(fontsize=8.5, loc="upper right", frameon=True)
    sns.despine(ax=axes[1], top=True, right=True)

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "real_02_gap_ipa_matrix.png"), dpi=180)
    fig.savefig(os.path.join(FIG_DIR, "real_02_gap_ipa_matrix.svg"), format="svg", transparent=True)
    plt.close(fig)

    return df_gap


def analyze_lifecycle_branches_and_seasonality(nat_20s_26, nat_monthly, pnu_pop):
    print("\n" + "=" * 72)
    print("STEP 3. 도서 수명주기(Book Age), 분관별 특성 및 월별 계절성 EDA")
    print("=" * 72)

    age_nat = nat_20s_26["book_age"].dropna()
    age_nat = age_nat[(age_nat >= 0) & (age_nat <= 35)]
    age_pnu = pnu_pop["book_age"].dropna()
    age_pnu = age_pnu[(age_pnu >= 0) & (age_pnu <= 35)]

    u_stat, p_val = stats.mannwhitneyu(age_pnu, age_nat, alternative="two-sided")
    print(f"  ✓ 도서 연령(Book Age) 비교:")
    print(f"    - 전국 20대 인기대출: 평균 {age_nat.mean():.2f}년, 중앙값 {age_nat.median():.1f}년 (출간 3년 이내 비중: {(age_nat<=3).mean()*100:.1f}%)")
    print(f"    - 부산대 도서관 인기대출: 평균 {age_pnu.mean():.2f}년, 중앙값 {age_pnu.median():.1f}년 (출간 3년 이내 비중: {(age_pnu<=3).mean()*100:.1f}%)")
    print(f"    - Mann-Whitney U 검정: U={u_stat:,.0f}, p={p_val:.4e}")

    # 분관별 KDC 비중 테이블
    branch_kdc = pd.crosstab(pnu_pop["primary_branch"], pnu_pop["kdc_name"], normalize="index") * 100
    print("\n  ✓ 부산대 5개 분관별 인기대출 상위 KDC 비중(%):")
    print(branch_kdc.round(1).to_string())

    # --- 시각화 3: Book Age KDE + 분관별 히트맵 ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=160)
    sns.kdeplot(age_nat, fill=True, color=PNU_BLUE, alpha=0.25, linewidth=2.4, label=f"전국 20대 (중앙값 {age_nat.median():.1f}년)", ax=axes[0])
    sns.kdeplot(age_pnu, fill=True, color=PNU_GREEN, alpha=0.25, linewidth=2.4, label=f"부산대 도서관 (중앙값 {age_pnu.median():.1f}년)", ax=axes[0])
    axes[0].axvline(age_nat.median(), color=PNU_BLUE, linestyle="--", alpha=0.8)
    axes[0].axvline(age_pnu.median(), color=PNU_GREEN, linestyle="--", alpha=0.8)
    axes[0].set_xlim(0, 20)
    axes[0].set_title(f"도서 수명주기(Book Age) 실제 분포 비교 (p={p_val:.2e})", fontsize=12.5, fontweight="bold", color=PNU_NAVY)
    axes[0].set_xlabel("출판 후 경과 연수 (년)", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("밀도 (Density)", fontsize=10, fontweight="bold")
    axes[0].legend(frameon=True, fontsize=9.5)
    sns.despine(ax=axes[0], top=True, right=True)

    cmap_b = sns.blend_palette(["#F8FAFC", "#BAE6FD", "#005BAC", "#002B5C"], as_cmap=True)
    sns.heatmap(branch_kdc.round(1), annot=True, fmt=".1f", cmap=cmap_b, linewidths=1.2, linecolor="#FFFFFF", cbar_kws={"label": "분관 내 비중 (%)"}, ax=axes[1])
    axes[1].set_title("부산대 5개 분관별 인기대출 KDC 주제 특화도 (%)", fontsize=12.5, fontweight="bold", color=PNU_NAVY)
    axes[1].set_xlabel("")
    axes[1].set_ylabel("")
    axes[1].tick_params(axis="x", rotation=30, labelsize=8.5)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "real_03_book_age_branches.png"), dpi=180)
    fig.savefig(os.path.join(FIG_DIR, "real_03_book_age_branches.svg"), format="svg", transparent=True)
    plt.close(fig)

    # --- 시각화 4: 실제 12개월 월별 전국 20대 KDC 계절성 히트맵 ---
    m_piv = nat_monthly.pivot_table(index="kdc_name", columns="year_month", values="loan_cnt", aggfunc="sum", fill_value=0)
    # 월별 각 주제의 지수화 (주제별 12개월 평균 = 100 기준 계절지수!)
    m_idx = m_piv.div(m_piv.mean(axis=1), axis=0) * 100
    m_idx = m_idx.loc[m_piv.sum(axis=1).sort_values(ascending=False).index[:7]]  # 상위 7개 핵심 주제

    fig, ax = plt.subplots(figsize=(11.5, 4.8), dpi=160)
    cmap_s = sns.blend_palette(["#F0FDF4", "#BAE6FD", "#0284C7", "#002B5C"], as_cmap=True)
    sns.heatmap(m_idx.round(0), annot=True, fmt=".0f", cmap=cmap_s, linewidths=1.2, linecolor="#FFFFFF", cbar_kws={"label": "월별 계절 지수 (연평균=100)"}, ax=ax)
    ax.set_title("[실제 12개월 시계열] 전국 20대 주요 KDC 분야별 월간 대출 계절지수 (2025-11 ~ 2026-10)", fontsize=13, fontweight="bold", color=PNU_NAVY, pad=12)
    ax.set_xlabel("연월 (학사일정: 1·2·7·8월 방학 / 3·9월 개강 / 4·6·10·12월 시험)", fontsize=10, fontweight="bold")
    ax.set_ylabel("")
    plt.xticks(rotation=25, fontsize=9.5)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "real_04_monthly_seasonality.png"), dpi=180)
    fig.savefig(os.path.join(FIG_DIR, "real_04_monthly_seasonality.svg"), format="svg", transparent=True)
    plt.close(fig)

    return {"age_nat_med": float(age_nat.median()), "age_pnu_med": float(age_pnu.median()), "age_pval": float(p_val)}


def analyze_unmet_demand_and_hidden_gems(unmet, pnu_pop):
    print("\n" + "=" * 72)
    print("STEP 4. 전국 20대 TOP 300 × 부산대 도서관 실시간 소장·복본 교차분석")
    print("=" * 72)

    total_n = len(unmet)
    owned = unmet[unmet["pnu_owned"] == True]
    not_owned = unmet[unmet["pnu_owned"] == False]
    sold_out = owned[owned["pnu_available"] == 0]
    with_holds = owned[owned["pnu_holds"] > 0]
    idle_gems = owned[(owned["pnu_copies"] >= 1) & (owned["pnu_charged"] == 0)]

    print(f"  ✓ 전국 20대 TOP {total_n} 부산대 보유 현황:")
    print(f"    - 부산대 소장: {len(owned)}권 ({len(owned)/total_n*100:.1f}%)  |  미소장(기회손실): {len(not_owned)}권 ({len(not_owned)/total_n*100:.1f}%)")
    print(f"    - 소장 도서 중 현재 전부 대출중(대출가능 0권·품절): {len(sold_out)}권 ({len(sold_out)/max(len(owned),1)*100:.1f}%)")
    print(f"    - 소장 도서 중 실제 예약 대기자 존재: {len(with_holds)}권 (총 예약 대기 {int(owned['pnu_holds'].sum())}명)")
    print(f"    - [행사 2 타깃] 소장중이나 현재 대출 0권(서가 대기중 '숨은 양서' 후보): {len(idle_gems)}권")

    # 우선 수서/복본 추천 스코어링 (미소장 또는 대출가능 0권 / 예약 대기자 존재)
    unmet["status_cat"] = np.where(
        ~unmet["pnu_owned"], "미소장 (신규 수서)",
        np.where(unmet["pnu_available"] == 0, "소장·전량 대출중 (복본 부족)",
                 np.where(unmet["pnu_charged"] > 0, "소장·일부 대출중 (정상)", "소장·전량 서가대기 (숨은 양서 후보)"))
    )

    # 1) 신규 수서 1순위 (미소장 중 전국 20대 대출건수 상위)
    top_missing = not_owned.sort_values("nat_20s_loan_cnt", ascending=False).head(30)
    top_missing.to_csv(os.path.join(TBL_DIR, "recommend_new_acquisitions_top30.csv"), index=False, encoding="utf-8-sig")

    # 2) 복본 확충 1순위 (소장중이나 전량 대출중 + 예약 대기자 + 전국 20대 상위)
    top_copy_shortage = owned[(owned["pnu_available"] == 0) | (owned["pnu_holds"] > 0)].sort_values(
        by=["pnu_holds", "nat_20s_loan_cnt"], ascending=False
    ).head(30)
    top_copy_shortage.to_csv(os.path.join(TBL_DIR, "recommend_extra_copies_top30.csv"), index=False, encoding="utf-8-sig")

    # 3) 숨은 양서 심폐소생전 2.0 후보 리스트 (전국 20대 상위인데 부산대 서가에 그대로 꽂혀 있는 책)
    top_hidden_gems = idle_gems.sort_values("nat_20s_loan_cnt", ascending=False).head(30)
    top_hidden_gems.to_csv(os.path.join(TBL_DIR, "event2_hidden_gems_top30.csv"), index=False, encoding="utf-8-sig")

    # 4) 부산대 자체 인기대출 중 복본 과부하 TOP 30 (모델 C 적정 복본 공식 적용)
    # popular-charged-books의 charge_cnt_total은 최근 30일 기준 대출건수 -> 연간 환산(*12) + 현재 예약대기자 대기수요(*6)
    pnu_press = pnu_pop[pnu_pop["total_copies"] > 0].copy()
    pnu_press["est_annual_demand"] = pnu_press["charge_cnt_total"] * 12 + pnu_press["hold_count"] * 6
    pnu_press["optimal_copies"] = np.ceil((pnu_press["est_annual_demand"] * 14) / (365 * 0.70)).clip(lower=1).astype(int)
    # 현재 예약 대기자(hold_count >= 3)가 있고 100% 대출중이면 최소 1권 이상 추가 권고 보장
    pnu_press["optimal_copies"] = np.where(
        (pnu_press["utilization_rate"] >= 0.8) & (pnu_press["hold_count"] >= 3),
        np.maximum(pnu_press["optimal_copies"], pnu_press["total_copies"].astype(int) + np.ceil(pnu_press["hold_count"] / 3).astype(int)),
        pnu_press["optimal_copies"]
    )
    pnu_press["extra_copies_needed"] = np.maximum(0, pnu_press["optimal_copies"] - pnu_press["total_copies"].astype(int))
    pnu_press["est_cost_krw"] = pnu_press["extra_copies_needed"] * pnu_press["price_krw"].fillna(18000)

    pnu_bottleneck_top = pnu_press[(pnu_press["utilization_rate"] >= 0.75) | (pnu_press["hold_count"] > 0)].sort_values(
        by=["hold_count", "utilization_rate", "charge_cnt_total"], ascending=False
    )
    pnu_bottleneck_top.head(30).to_csv(os.path.join(TBL_DIR, "pnu_internal_bottleneck_top30.csv"), index=False, encoding="utf-8-sig")

    print("\n  [샘플 1] 전국 20대 인기 TOP 중 부산대 미소장 신규 수서 1순위 TOP 8:")
    print(top_missing[["nat_rank", "title", "author", "kdc_name", "nat_20s_loan_cnt"]].head(8).to_string(index=False))

    print("\n  [샘플 2] 부산대 소장중이나 현재 대출가능 0권 / 예약적체 복본 확충 1순위 TOP 8:")
    print(top_copy_shortage[["nat_rank", "title", "pnu_copies", "pnu_charged", "pnu_holds", "nat_20s_loan_cnt"]].head(8).to_string(index=False))

    print("\n  [샘플 3] [행사 2: 물결서가 2.0] 전국 20대는 열광하는데 부산대 서가에 전량 대기중인 숨은 양서 TOP 8:")
    print(top_hidden_gems[["nat_rank", "title", "author", "kdc_name", "pnu_copies", "nat_20s_loan_cnt"]].head(8).to_string(index=False))

    # --- 시각화 5: 미충족 수요 현황 & 미소장/품절 도서 KDC 분포 ---
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=160)
    status_counts = unmet["status_cat"].value_counts()
    order_s = [
        "소장·일부 대출중 (정상)",
        "소장·전량 대출중 (복본 부족)",
        "소장·전량 서가대기 (숨은 양서 후보)",
        "미소장 (신규 수서)",
    ]
    order_s = [o for o in order_s if o in status_counts.index]
    vals = [status_counts[o] for o in order_s]
    cols_s = [PNU_BLUE, PNU_GREEN, "#38BDF8", PNU_NAVY][:len(order_s)]

    bars = axes[0].barh(order_s, vals, color=cols_s, height=0.58)
    for b, v in zip(bars, vals):
        axes[0].text(v + 3, b.get_y() + b.get_height()/2, f"{v}권 ({v/total_n*100:.1f}%)", va="center", fontsize=10, fontweight="bold", color=PNU_NAVY)
    axes[0].set_xlim(0, max(vals) * 1.28)
    axes[0].set_title(f"전국 20대 인기 TOP {total_n}의 부산대 도서관 실시간 소장·가용 현황", fontsize=12, fontweight="bold", color=PNU_NAVY)
    axes[0].set_xlabel("도서 종수 (권)", fontsize=10, fontweight="bold")
    sns.despine(ax=axes[0], top=True, right=True)

    # 우측: 미소장 + 전량대출중(즉시 수서/복본 필요군)의 KDC 분포
    urgent = unmet[unmet["status_cat"].isin(["미소장 (신규 수서)", "소장·전량 대출중 (복본 부족)"])]
    urg_kdc = urgent.groupby(["kdc_name", "status_cat"]).size().unstack(fill_value=0)
    urg_kdc["tot"] = urg_kdc.sum(axis=1)
    urg_kdc = urg_kdc.sort_values("tot", ascending=True).drop(columns=["tot"])
    urg_kdc.plot(kind="barh", stacked=True, color=[PNU_NAVY, PNU_GREEN], ax=axes[1], width=0.65)
    axes[1].set_title("미충족 수요(미소장 + 전량 대출중) 도서의 KDC 주제 분포", fontsize=12, fontweight="bold", color=PNU_NAVY)
    axes[1].set_xlabel("긴급 수서/복본 검토 대상 종수", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("")
    axes[1].legend(title="", frameon=True, fontsize=9)
    sns.despine(ax=axes[1], top=True, right=True)

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "real_05_unmet_demand_status.png"), dpi=180)
    fig.savefig(os.path.join(FIG_DIR, "real_05_unmet_demand_status.svg"), format="svg", transparent=True)
    plt.close(fig)

    return {
        "total_checked": total_n,
        "owned": len(owned),
        "not_owned": len(not_owned),
        "sold_out": len(sold_out),
        "with_holds": len(with_holds),
        "idle_gems": len(idle_gems),
    }


def run_predictive_models_and_backtesting(nat_20s_25, nat_20s_26, pnu_pop, df_gap):
    print("\n" + "=" * 72)
    print("STEP 5. 예측 모델링 (모델 A1·A2) 및 오프라인 수서 예산 백테스팅")
    print("=" * 72)

    # ------------------------------------------------------------------
    # [모델 A1] 부산대 도서관 946권 실제 데이터: 복본 과부하(대출가동률 >= 0.75 또는 예약대기 > 0) 예측 분류 모델
    # ------------------------------------------------------------------
    df_m1 = pnu_pop[pnu_pop["total_copies"] > 0].copy()
    df_m1["target_bottleneck"] = ((df_m1["utilization_rate"] >= 0.75) | (df_m1["hold_count"] > 0)).astype(int)
    df_m1["kdc_major_str"] = df_m1["kdc_major"].fillna(-1).astype(int).astype(str)
    df_m1["book_age_clean"] = df_m1["book_age"].fillna(df_m1["book_age"].median()).clip(0, 40)
    df_m1["price_clean"] = df_m1["price_krw"].fillna(df_m1["price_krw"].median())
    df_m1["is_domestic"] = df_m1["biblio_type"].fillna("").str.contains("국내").astype(int)
    df_m1["log_nat26"] = np.log1p(df_m1["nat26_loan"])
    df_m1["log_nat25"] = np.log1p(df_m1["nat25_loan"])

    num_cols1 = ["book_age_clean", "total_copies", "price_clean", "charge_cnt_total", "in_nat_20s_2026", "log_nat26", "log_nat25", "is_domestic"]
    cat_cols1 = ["kdc_major_str", "primary_branch"]

    X1 = df_m1[num_cols1 + cat_cols1]
    y1 = df_m1["target_bottleneck"]

    pre1 = ColumnTransformer([
        ("num", "passthrough", num_cols1),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols1),
    ])

    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models_cls = {
        "LogisticRegression (Baseline)": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(n_estimators=250, max_depth=8, random_state=42, class_weight="balanced"),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=180, max_depth=4, learning_rate=0.05, random_state=42),
    }

    print(f"  [모델 A1] 부산대 도서관 복본 과부하(가동률≥75% 또는 예약존재) 예측 (N={len(df_m1)}, 양성비율={y1.mean()*100:.1f}%):")
    m1_scores = {}
    best_cls_pipe = None
    best_auc = -1
    for name, clf in models_cls.items():
        pipe = Pipeline([("pre", pre1), ("clf", clf)])
        aucs = cross_val_score(pipe, X1, y1, cv=cv5, scoring="roc_auc")
        aps = cross_val_score(pipe, X1, y1, cv=cv5, scoring="average_precision")
        m1_scores[name] = {"roc_auc": float(aucs.mean()), "pr_auc": float(aps.mean())}
        print(f"    - {name:30s}: ROC-AUC = {aucs.mean():.4f} (±{aucs.std():.3f}), PR-AUC = {aps.mean():.4f}")
        if aucs.mean() > best_auc:
            best_auc = aucs.mean()
            best_cls_pipe = pipe

    best_cls_pipe.fit(X1, y1)
    # 피처 중요도 추출
    feat_names = num_cols1 + list(best_cls_pipe.named_steps["pre"].named_transformers_["cat"].get_feature_names_out(cat_cols1))
    clf_step = best_cls_pipe.named_steps["clf"]
    if hasattr(clf_step, "feature_importances_"):
        imps = clf_step.feature_importances_
    else:
        imps = np.abs(clf_step.coef_[0])
    imp_df = pd.DataFrame({"feature": feat_names, "importance": imps}).sort_values("importance", ascending=False).head(10)

    # ------------------------------------------------------------------
    # [모델 A2] 시점 분할(2025 -> 2026) 미래 대출 수요 예측 & 오프라인 수서 예산 백테스팅
    # ------------------------------------------------------------------
    # 2025년 TOP 1000 도서의 2026년 실제 대출건수 매칭 (2026년 TOP 1000 미진입 시 보수적으로 2026 최소값의 30% 또는 0으로 처리)
    d25 = nat_20s_25.groupby("isbn13", as_index=False).agg(
        title=("서명", "first"),
        publisher=("출판사", "first"),
        author=("저자", "first"),
        kdc_major=("kdc_major", "first"),
        pub_year=("pub_year", "first"),
        rank_2025=("rank", "min"),
        loan_2025=("loan_cnt", "max"),
    )
    d26 = nat_20s_26.groupby("isbn13", as_index=False).agg(
        rank_2026=("rank", "min"),
        loan_2026=("loan_cnt", "max"),
    )
    df_bt = d25.merge(d26, on="isbn13", how="left")
    df_bt["in_top1000_2026"] = df_bt["loan_2026"].notna().astype(int)
    df_bt["loan_2026_actual"] = df_bt["loan_2026"].fillna(0)
    df_bt["book_age_2025"] = (2025 - df_bt["pub_year"]).fillna(5).clip(0, 40)
    df_bt["log_loan_2025"] = np.log1p(df_bt["loan_2025"])
    # 출판사별 2025년 TOP 1000 등재 종수 (출판사 파워 피처)
    pub_cnt = df_bt["publisher"].value_counts()
    df_bt["pub_power_2025"] = df_bt["publisher"].map(pub_cnt).fillna(1)
    # 저자별 2025년 TOP 1000 등재 종수
    auth_cnt = df_bt["author"].value_counts()
    df_bt["author_power_2025"] = df_bt["author"].map(auth_cnt).fillna(1)
    df_bt["kdc_str"] = df_bt["kdc_major"].fillna(-1).astype(int).astype(str)

    num_cols2 = ["log_loan_2025", "rank_2025", "book_age_2025", "pub_power_2025", "author_power_2025"]
    cat_cols2 = ["kdc_str"]
    X2 = df_bt[num_cols2 + cat_cols2]
    y2 = df_bt["loan_2026_actual"]

    pre2 = ColumnTransformer([
        ("num", "passthrough", num_cols2),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols2),
    ])

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    reg_models = {
        "Ridge (Baseline)": Ridge(alpha=10.0),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=250, max_depth=8, random_state=42),
        "GradientBoostingRegressor": GradientBoostingRegressor(n_estimators=180, max_depth=4, learning_rate=0.05, random_state=42),
    }

    print(f"\n  [모델 A2] 2025년 데이터 ➔ 2026년 실제 대출건수 예측 (N={len(df_bt)}, 2026년 TOP1000 잔존율={df_bt['in_top1000_2026'].mean()*100:.1f}%):")
    oof_preds = {}
    m2_scores = {}
    for name, reg in reg_models.items():
        preds = np.zeros(len(df_bt))
        for tr_idx, va_idx in kf.split(X2):
            pipe = Pipeline([("pre", pre2), ("reg", reg)])
            pipe.fit(X2.iloc[tr_idx], y2.iloc[tr_idx])
            preds[va_idx] = np.clip(pipe.predict(X2.iloc[va_idx]), 0, None)
        rmse = np.sqrt(mean_squared_error(y2, preds))
        mae = mean_absolute_error(y2, preds)
        r2 = r2_score(y2, preds)
        # Precision@100: 예측 상위 100권 중 실제 2026년 TOP 200 진입 비율
        top100_pred_idx = np.argsort(preds)[::-1][:100]
        actual_top200_idx = set(np.argsort(y2.values)[::-1][:200])
        prec_at_100 = len(set(top100_pred_idx) & actual_top200_idx) / 100.0
        oof_preds[name] = preds
        m2_scores[name] = {"rmse": float(rmse), "mae": float(mae), "r2": float(r2), "precision_at_100": float(prec_at_100)}
        print(f"    - {name:26s}: RMSE={rmse:6.1f}, MAE={mae:5.1f}, R²={r2:.4f}, Precision@100(TOP200적중)={prec_at_100*100:.1f}%")

    # 오프라인 수서 예산 백테스팅 (가상 예산: 100권 구매 시 2026년 실제 획득 총 대출수 비교)
    # 1) 전략 A (Baseline: 부산대 기존 장서 KDC 비중대로 층화 무작위 100권 구매, 200회 몬테카를로 평균)
    rng = np.random.default_rng(42)
    kdc_weights = df_gap.set_index("kdc_major")["pnu_holdings_pct"].to_dict()
    book_w = df_bt["kdc_major"].map(kdc_weights).fillna(1.0).values
    book_w = book_w / book_w.sum()
    mc_loans = [df_bt["loan_2026_actual"].values[rng.choice(len(df_bt), size=100, replace=False, p=book_w)].sum() for _ in range(300)]
    base_strat_loans = float(np.mean(mc_loans))

    # 2) 전략 B (단순 직전연도 2025 순위 상위 100권 구매)
    rule_strat_loans = float(df_bt.sort_values("loan_2025", ascending=False).head(100)["loan_2026_actual"].sum())

    # 3) 전략 C (Proposed: GradientBoosting 예측 수요 상위 100권 구매)
    best_reg_name = max(m2_scores, key=lambda k: m2_scores[k]["r2"])
    df_bt["pred_2026"] = oof_preds[best_reg_name]
    ml_strat_loans = float(df_bt.sort_values("pred_2026", ascending=False).head(100)["loan_2026_actual"].sum())

    lift_vs_base = (ml_strat_loans - base_strat_loans) / base_strat_loans * 100
    lift_vs_rule = (ml_strat_loans - rule_strat_loans) / rule_strat_loans * 100

    print("\n  [오프라인 수서 예산 백테스팅] 동일 예산(100권 구매) 기준 2026년 실제 획득 총 대출 건수:")
    print(f"    1) 기존 관행 (부산대 KDC 장서비중 비례 구매): {base_strat_loans:,.0f}건")
    print(f"    2) 단순 규칙 (2025년 대출 상위 100권 구매):    {rule_strat_loans:,.0f}건")
    print(f"    3) 제안 모델 ({best_reg_name} 예측 상위 100권): {ml_strat_loans:,.0f}건 (관행 대비 +{lift_vs_base:.1f}%, 단순규칙 대비 {lift_vs_rule:+.2f}%)")

    bt_summary = pd.DataFrame([
        {"전략": "1) 기존 관행 수서\n(장서 비중 비례)", "2026_실제_총대출": base_strat_loans},
        {"전략": "2) 단순 규칙 수서\n(전년도 순위 상위)", "2026_실제_총대출": rule_strat_loans},
        {"전략": f"3) 제안 예측모델 수서\n({best_reg_name.replace('Regressor','')})", "2026_실제_총대출": ml_strat_loans},
    ])
    bt_summary.to_csv(os.path.join(TBL_DIR, "offline_backtesting_results.csv"), index=False, encoding="utf-8-sig")

    # --- 시각화 6: 피처 중요도 + 2025->2026 예측 산점도 + 오프라인 백테스팅 리프트 ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=160)

    # Panel 1: 모델 A1 Feature Importance
    clean_feat_labels = {
        "charge_cnt_total": "부산대 최근 대출수",
        "total_copies": "부산대 소장 복본수",
        "book_age_clean": "도서 연령(Book Age)",
        "price_clean": "도서 정가(KRW)",
        "log_nat26": "전국20대 2026 대출(log)",
        "log_nat25": "전국20대 2025 대출(log)",
        "in_nat_20s_2026": "전국20대 TOP1000 여부",
        "is_domestic": "국내단행본 여부",
    }
    imp_df["label"] = imp_df["feature"].apply(lambda f: clean_feat_labels.get(f, f.replace("primary_branch_", "분관:").replace("kdc_major_str_", "KDC:")))
    sns.barplot(data=imp_df.head(8), x="importance", y="label", color=PNU_BLUE, ax=axes[0])
    axes[0].set_title("[모델 A1] 복본 과부하 예측 주요 피처", fontsize=11.5, fontweight="bold", color=PNU_NAVY)
    axes[0].set_xlabel("Feature Importance", fontsize=9.5, fontweight="bold")
    axes[0].set_ylabel("")
    sns.despine(ax=axes[0], top=True, right=True)

    # Panel 2: 모델 A2 Actual vs Predicted (2026)
    axes[1].scatter(df_bt["pred_2026"], df_bt["loan_2026_actual"], alpha=0.45, s=28, color=PNU_GREEN, edgecolors=PNU_NAVY, linewidth=0.3)
    lim = max(df_bt["pred_2026"].max(), df_bt["loan_2026_actual"].max()) * 1.05
    axes[1].plot([0, lim], [0, lim], linestyle="--", color=PNU_NAVY, linewidth=1.3)
    axes[1].set_title(f"[모델 A2] 2026 실제 vs 예측 대출 (R²={m2_scores[best_reg_name]['r2']:.3f})", fontsize=11.5, fontweight="bold", color=PNU_NAVY)
    axes[1].set_xlabel("예측 대출건수 (2025 피처 기반)", fontsize=9.5, fontweight="bold")
    axes[1].set_ylabel("실제 2026 대출건수", fontsize=9.5, fontweight="bold")
    sns.despine(ax=axes[1], top=True, right=True)

    # Panel 3: 오프라인 백테스팅 비교
    b_colors = ["#94A3B8", PNU_BLUE, PNU_GREEN]
    bars = axes[2].bar(bt_summary["전략"], bt_summary["2026_실제_총대출"], color=b_colors, width=0.55)
    for b, val in zip(bars, bt_summary["2026_실제_총대출"]):
        axes[2].text(b.get_x() + b.get_width()/2, val + lim*0.35, f"{val:,.0f}건", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=PNU_NAVY)
    axes[2].set_ylim(0, max(bt_summary["2026_실제_총대출"]) * 1.2)
    axes[2].set_title(f"오프라인 수서 백테스팅 (관행 대비 +{lift_vs_base:.1f}%)", fontsize=11.5, fontweight="bold", color=PNU_NAVY)
    axes[2].set_ylabel("동일 예산(100권) 2026 실제 총 대출", fontsize=9.5, fontweight="bold")
    axes[2].tick_params(axis="x", labelsize=8.5)
    sns.despine(ax=axes[2], top=True, right=True)

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "real_06_ml_backtesting.png"), dpi=180)
    fig.savefig(os.path.join(FIG_DIR, "real_06_ml_backtesting.svg"), format="svg", transparent=True)
    plt.close(fig)

    return {"m1_scores": m1_scores, "m2_scores": m2_scores, "best_reg": best_reg_name, "lift_vs_base": lift_vs_base, "lift_vs_rule": lift_vs_rule, "base_loans": base_strat_loans, "rule_loans": rule_strat_loans, "ml_loans": ml_strat_loans}


def main():
    nat_20s_26, nat_20s_25, nat_all_26, nat_monthly, pnu_pop, pnu_hold_kdc, unmet = load_and_preprocess()
    df_gap = analyze_kdc_gap_and_ipa(nat_20s_26, nat_all_26, pnu_pop, pnu_hold_kdc)
    life_stats = analyze_lifecycle_branches_and_seasonality(nat_20s_26, nat_monthly, pnu_pop)
    unmet_stats = analyze_unmet_demand_and_hidden_gems(unmet, pnu_pop)
    ml_stats = run_predictive_models_and_backtesting(nat_20s_25, nat_20s_26, pnu_pop, df_gap)

    summary = {
        "lifecycle": life_stats,
        "unmet_demand": unmet_stats,
        "ml_and_backtesting": ml_stats,
    }
    with open(os.path.join(PROC_DIR, "analysis_summary_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n🎉 전체 실제 데이터 분석, 예측 모델링, 백테스팅 및 시각화 6종 생성 완료!")


if __name__ == "__main__":
    main()
