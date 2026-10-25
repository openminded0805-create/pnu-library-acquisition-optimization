"""
부산대학교 도서관 수서 최적화 수리모델 및 모션그래픽 (Manim Community Edition 스크립트)
실행 방법 (Manim 및 ffmpeg 설치 환경):
    manim -pqh src/visualization/manim_scenes.py AcquisitionGapScene
    manim -pqh src/visualization/manim_scenes.py IPAMatrixScene
"""
try:
    from manim import *
except ImportError:
    # Manim 미설치 환경에서도 모듈 구조를 참조할 수 있도록 예외 처리
    pass

# 부산대학교 도서관 테마 색상 (PNU Blue & Green)
PNU_NAVY = "#003876"
PNU_BLUE = "#005BAC"
PNU_GREEN = "#00843D"
PNU_EMERALD = "#10B981"


class AcquisitionGapScene(Scene if 'Scene' in globals() else object):
    """
    [Manim Scene 1] 수서 불균형 지수(Supply-Demand Gap) 수리 모델 및 동적 바 차트 변환
    Gap_k = Demand_k(%) - Supply_k(%)
    """
    def construct(self):
        title = Text("수서 불균형 지수 (Supply-Demand Gap) 모델", font="Malgun Gothic", font_size=34, color=PNU_BLUE)
        title.to_edge(UP)

        formula = MathTex(
            r"\text{Gap}_k = \frac{L_k}{\sum L_i} \times 100 - \frac{H_k}{\sum H_i} \times 100",
            font_size=38, color=WHITE
        )
        formula.next_to(title, DOWN, buff=0.4)

        self.play(Write(title), run_time=1.0)
        self.play(FadeIn(formula, shift=UP * 0.3), run_time=1.2)

        # 초기 장서 비중(Supply) vs 실제 대출 비중(Demand)
        supply_vals = [4.2, 9.5, 19.5, 18.0, 11.2]
        demand_vals = [14.2, 18.5, 17.8, 15.2, 4.8]
        labels = ["004 IT/AI", "320 경제", "500 공학", "810 소설", "900 역사"]

        chart_supply = BarChart(
            values=supply_vals,
            bar_names=labels,
            y_range=[0, 25, 5],
            y_length=4.0,
            x_length=8.5,
            bar_colors=[PNU_BLUE] * 5
        ).to_edge(DOWN, buff=0.6)

        chart_demand = BarChart(
            values=demand_vals,
            bar_names=labels,
            y_range=[0, 25, 5],
            y_length=4.0,
            x_length=8.5,
            bar_colors=[PNU_EMERALD, PNU_EMERALD, PNU_BLUE, PNU_BLUE, "#64748B"]
        ).to_edge(DOWN, buff=0.6)

        self.play(Create(chart_supply), run_time=1.5)
        self.wait(0.8)
        self.play(Transform(chart_supply, chart_demand), run_time=2.0)
        self.wait(1.5)


class IPAMatrixScene(Scene if 'Scene' in globals() else object):
    """
    [Manim Scene 2] 장서 비중(X) × 대출 수요(Y) IPA 4분면 매트릭스 벡터 애니메이션
    """
    def construct(self):
        axes = Axes(
            x_range=[0, 24, 4],
            y_range=[0, 24, 4],
            x_length=7.5,
            y_length=5.5,
            axis_config={"color": PNU_BLUE, "include_tip": True}
        )
        v_line = DashedLine(axes.c2p(10, 0), axes.c2p(10, 24), color=PNU_EMERALD)
        h_line = DashedLine(axes.c2p(0, 10), axes.c2p(24, 10), color=PNU_EMERALD)

        self.play(Create(axes), Create(v_line), Create(h_line), run_time=1.5)

        # 2사분면(최우선 수서 확충) 포인트 강조
        pts = [(4.2, 14.2), (9.5, 18.5), (4.8, 11.4)]
        dots = VGroup(*[Dot(axes.c2p(x, y), color=PNU_EMERALD, radius=0.12) for x, y in pts])
        self.play(LaggedStart(*[GrowFromCenter(d) for d in dots], lag_ratio=0.25))
        self.wait(1.5)
