"""
부산대학교 도서관(PNU Library) 수서 최적화 분석 계획 - Seaborn 시각화 생성 스크립트
테마: 부산대학교 공식 컬러 (PNU Blue #003876, #005BAC / PNU Green #00843D, #10B981)
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 한글 폰트 설정 (Windows: Malgun Gothic)
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['svg.fonttype'] = 'none'  # SVG 내 텍스트를 웹폰트/애니메이션 가능하도록 유지

OUTPUT_DIR = os.path.join("outputs", "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 부산대학교 도서관 컬러 팔레트 (단색 블루 & 그린 계열)
PNU_NAVY = "#003876"
PNU_BLUE = "#005BAC"
PNU_LIGHT_BLUE = "#3B82F6"
PNU_GREEN = "#00843D"
PNU_EMERALD = "#10B981"
PNU_SLATE = "#64748B"
BG_COLOR = "#FFFFFF"

sns.set_theme(style="whitegrid", rc={
    "font.family": "Malgun Gothic",
    "axes.unicode_minus": False,
    "axes.edgecolor": "#CBD5E1",
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.alpha": 0.7
})


def create_chart1_kdc_comparison():
    """차트 1: KDC 주제분류별 대출 수요 비교 (전국 20대 vs 부산대학교 도서관)"""
    categories = [
        "000 총류/IT", "100 철학/심리", "300 사회/경제",
        "400 자연과학", "500 기술/공학", "700 언어/어학",
        "800 문학", "900 역사/지리"
    ]
    df = pd.DataFrame({
        "KDC 주제": categories * 2,
        "비중(%)": [
            5.2, 8.4, 16.5, 4.1, 6.8, 5.5, 44.2, 9.3,   # 전국 20대 (도서관정보나루)
            9.8, 7.1, 24.6, 11.4, 18.2, 8.9, 14.5, 5.5   # 부산대학교 도서관
        ],
        "구분": ["전국 20대 인기대출 (도서관정보나루)"] * 8 + ["부산대학교 도서관 대출 (추정 모델)"] * 8
    })

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    palette = [PNU_LIGHT_BLUE, PNU_GREEN]
    sns.barplot(
        data=df, x="KDC 주제", y="비중(%)", hue="구분",
        palette=palette, ax=ax, edgecolor="none", alpha=0.92
    )
    ax.set_title("KDC 주제별 대출 수요 비교: 전국 20대 vs 부산대학교 도서관", fontsize=14, fontweight="bold", color=PNU_NAVY, pad=15)
    ax.set_xlabel("")
    ax.set_ylabel("대출 점유율 (%)", fontsize=11, fontweight="bold", color=PNU_NAVY)
    ax.set_ylim(0, 50)
    ax.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=10, loc="upper right")
    plt.xticks(rotation=15, fontsize=9.5)
    sns.despine(top=True, right=True)
    plt.tight_layout()

    fig.savefig(os.path.join(OUTPUT_DIR, "seaborn_kdc_comparison.svg"), format="svg", transparent=True)
    fig.savefig(os.path.join(OUTPUT_DIR, "seaborn_kdc_comparison.png"), format="png", dpi=180)
    plt.close(fig)


def create_chart2_book_lifecycle_kde():
    """차트 2: 도서 연령(Book Age)에 따른 대출 생명주기 분포 (Seaborn KDE Plot)"""
    np.random.seed(42)
    # 전국 20대: 신간(출판 0~2년)에 강하게 집중
    nat_20s_age = np.random.gamma(shape=1.6, scale=1.1, size=1500)
    # 부산대: 전공/학술/고전 스테디셀러 효과로 2~7년까지 넓게 분포
    pnu_age = np.concatenate([
        np.random.gamma(shape=2.0, scale=1.4, size=900),
        np.random.normal(loc=5.5, scale=1.8, size=600)
    ])
    pnu_age = np.clip(pnu_age, 0, 15)
    nat_20s_age = np.clip(nat_20s_age, 0, 15)

    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=150)
    sns.kdeplot(nat_20s_age, fill=True, color=PNU_BLUE, alpha=0.25, linewidth=2.5, label="전국 20대 인기대출 (신간 베스트셀러 집중형)", ax=ax)
    sns.kdeplot(pnu_age, fill=True, color=PNU_GREEN, alpha=0.25, linewidth=2.5, label="부산대 도서관 인기대출 (전공·학술 스테디셀러 지속형)", ax=ax)

    ax.axvline(1.8, color=PNU_BLUE, linestyle="--", linewidth=1.3, alpha=0.8)
    ax.axvline(4.2, color=PNU_GREEN, linestyle="--", linewidth=1.3, alpha=0.8)
    ax.set_title("도서 수명주기(Book Age = 분석연도 - 출판연도) 밀도 분포 비교", fontsize=13.5, fontweight="bold", color=PNU_NAVY, pad=14)
    ax.set_xlabel("출판 후 경과 연수 (년)", fontsize=11, fontweight="bold", color=PNU_NAVY)
    ax.set_ylabel("대출 밀도 (Density)", fontsize=11, fontweight="bold", color=PNU_NAVY)
    ax.set_xlim(0, 12)
    ax.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=10)
    sns.despine(top=True, right=True)
    plt.tight_layout()

    fig.savefig(os.path.join(OUTPUT_DIR, "seaborn_lifecycle_kde.svg"), format="svg", transparent=True)
    fig.savefig(os.path.join(OUTPUT_DIR, "seaborn_lifecycle_kde.png"), format="png", dpi=180)
    plt.close(fig)


def create_chart3_seasonal_heatmap():
    """차트 3: 학사일정(월별) × KDC 주제별 대출 집중도 히트맵 (Seaborn Heatmap)"""
    months = ["3월(개강)", "4월(중간)", "5월", "6월(기말)", "7월(방학)", "8월(방학)", "9월(개강)", "10월(중간)", "11월", "12월(기말)"]
    topics = ["전공/공학(500)", "경제/취업(320)", "컴퓨터/AI(004)", "어학/자격증(700)", "한국문학/소설(810)", "심리/교양(180)"]

    data = np.array([
        [88, 95, 76, 92, 35, 40, 89, 96, 78, 94],  # 전공/공학
        [72, 68, 75, 65, 85, 90, 78, 70, 82, 68],  # 경제/취업
        [80, 78, 82, 75, 88, 92, 84, 80, 85, 77],  # 컴퓨터/AI
        [55, 48, 52, 45, 94, 96, 58, 50, 54, 48],  # 어학/자격증
        [60, 42, 68, 38, 92, 89, 62, 44, 70, 40],  # 한국문학/소설
        [65, 55, 72, 50, 84, 82, 68, 58, 74, 52],  # 심리/교양
    ])
    df_heat = pd.DataFrame(data, index=topics, columns=months)

    fig, ax = plt.subplots(figsize=(9.2, 4.5), dpi=150)
    cmap = sns.blend_palette(["#F0FDF4", "#BAE6FD", "#0284C7", "#003876"], as_cmap=True)
    sns.heatmap(
        df_heat, annot=True, fmt="d", cmap=cmap, linewidths=1.5, linecolor="#FFFFFF",
        cbar_kws={"label": "대출 활성 지수 (0-100)"}, ax=ax
    )
    ax.set_title("부산대 학사일정(월별) × KDC 핵심 주제 대출 집중도 히트맵", fontsize=13.5, fontweight="bold", color=PNU_NAVY, pad=14)
    plt.xticks(rotation=20, fontsize=9.5)
    plt.yticks(rotation=0, fontsize=10)
    plt.tight_layout()

    fig.savefig(os.path.join(OUTPUT_DIR, "seaborn_seasonal_heatmap.svg"), format="svg", transparent=True)
    fig.savefig(os.path.join(OUTPUT_DIR, "seaborn_seasonal_heatmap.png"), format="png", dpi=180)
    plt.close(fig)


def create_chart4_ipa_scatter():
    """차트 4: 수서 최적화 IPA 포트폴리오 매트릭스 (Seaborn Scatterplot)"""
    df_ipa = pd.DataFrame({
        "주제": ["컴퓨터/AI(004)", "경제/재테크(320)", "심리학(180)", "공학/전공(500)", "한국소설(810)", "자연과학(400)", "역사/지리(900)", "철학일반(100)", "종교(200)", "기타예술(600)"],
        "장서보유비중(%)": [4.2, 9.5, 4.8, 19.5, 18.0, 12.5, 11.2, 8.5, 5.2, 6.6],
        "대출수요비중(%)": [14.2, 18.5, 11.4, 17.8, 15.2, 8.4, 4.8, 3.9, 2.1, 3.7],
        "복본부족도": [95, 88, 82, 70, 65, 45, 30, 25, 20, 28],
        "사분면": [
            "2사분면: 최우선 수서 확충", "2사분면: 최우선 수서 확충", "2사분면: 최우선 수서 확충",
            "1사분면: 집중 유지", "1사분면: 집중 유지", "1사분면: 집중 유지",
            "4사분면: 수서 예산 감축", "4사분면: 수서 예산 감축",
            "3사분면: 선별 수서", "3사분면: 선별 수서"
        ]
    })

    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=150)
    palette = {
        "2사분면: 최우선 수서 확충": PNU_GREEN,
        "1사분면: 집중 유지": PNU_BLUE,
        "3사분면: 선별 수서": "#64748B",
        "4사분면: 수서 예산 감축": "#94A3B8"
    }
    sns.scatterplot(
        data=df_ipa, x="장서보유비중(%)", y="대출수요비중(%)",
        hue="사분면", size="복본부족도", sizes=(120, 420),
        palette=palette, alpha=0.9, edgecolor=PNU_NAVY, linewidth=1.5, ax=ax
    )
    ax.axvline(10.0, color=PNU_NAVY, linestyle="--", linewidth=1.2, alpha=0.6)
    ax.axhline(10.0, color=PNU_NAVY, linestyle="--", linewidth=1.2, alpha=0.6)

    for _, row in df_ipa.iterrows():
        ax.text(row["장서보유비중(%)"] + 0.35, row["대출수요비중(%)"] + 0.3, row["주제"], fontsize=9, fontweight="bold", color="#1E293B")

    ax.set_title("IPA 포트폴리오 분석: 장서 비중(공급) vs 대출 비중(수요)", fontsize=13.5, fontweight="bold", color=PNU_NAVY, pad=14)
    ax.set_xlabel("현재 장서 보유 비중 (%) - 공급", fontsize=11, fontweight="bold", color=PNU_NAVY)
    ax.set_ylabel("인기대출 수요 비중 (%) - 수요", fontsize=11, fontweight="bold", color=PNU_NAVY)
    ax.set_xlim(1, 23)
    ax.set_ylim(0, 22)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True, facecolor="#F8FAFC", fontsize=9)
    sns.despine(top=True, right=True)
    plt.tight_layout()

    fig.savefig(os.path.join(OUTPUT_DIR, "seaborn_ipa_matrix.svg"), format="svg", transparent=True)
    fig.savefig(os.path.join(OUTPUT_DIR, "seaborn_ipa_matrix.png"), format="png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    create_chart1_kdc_comparison()
    create_chart2_book_lifecycle_kde()
    create_chart3_seasonal_heatmap()
    create_chart4_ipa_scatter()
    print("Seaborn SVG & PNG charts successfully generated in outputs/figures/")
