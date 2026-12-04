"""
실제 수집된 부산대 도서관(946권) + 도서관정보나루 전국 20대(TOP 300 교차검증) 데이터에서
온라인 새벽별당 3D v2용 핵심 실측 도서 50권 카탈로그(JSON)를 생성하는 스크립트
- 숨은 서가(행사 2): 18권 (전국 20대 인기 중 부산대 서가 전량 대기 — 문학/사회·경제/철학·심리/자연 골고루)
- 계절·분기별 전시(행사 1): 24권 (봄 6권 / 여름 6권 / 가을 6권 / 겨울 6권 — 분기 전환 시 서가가 완전히 변경!)
- 엄격기준 자동 추가구매 & 타 판본 안내(서비스 1): 8권 (실측 전량대출 & 예약>=5 & 권당>=1.0 8종)
"""
import os
import re
import json
import pandas as pd
import numpy as np

KDC_NAMES = {
    0: "000 총류/IT", 1: "100 철학/심리", 2: "200 종교", 3: "300 사회과학",
    4: "400 자연과학", 5: "500 기술과학", 6: "600 예술", 7: "700 언어",
    8: "800 문학", 9: "900 역사",
}

COVER_GRADIENTS = [
    "linear-gradient(155deg, #002b5c, #0f172a)",
    "linear-gradient(155deg, #065f46, #022c22)",
    "linear-gradient(155deg, #003876, #00843d)",
    "linear-gradient(155deg, #0369a1, #0f766e)",
    "linear-gradient(155deg, #1e3a5f, #1d4ed8)",
    "linear-gradient(155deg, #1e293b, #0f766e)",
    "linear-gradient(155deg, #312e81, #065f46)",
    "linear-gradient(155deg, #0c4a6e, #047857)",
]


def isbn10_to_13(isbn10: str) -> str:
    s = re.sub(r"[^0-9Xx]", "", str(isbn10))
    if len(s) == 13 and s.isdigit():
        return s
    if len(s) == 10:
        core = "978" + s[:9]
        total = sum(int(d) * (1 if i % 2 == 0 else 3) for i, d in enumerate(core))
        chk = (10 - (total % 10)) % 10
        return core + str(chk)
    return s


def clean_title(t: str) -> str:
    t = str(t or "").strip()
    t = re.sub(r"\s*[:=/].*$", "", t).strip()
    return t if len(t) >= 2 else str(t or "").strip()


def clean_author(a: str) -> str:
    a = str(a or "").strip()
    a = re.sub(r"^(지은이|저자|글|엮은이)\s*:\s*", "", a)
    a = re.sub(r"\s*(지음|저|엮음|옮김).*$", "", a)
    a = a.split(";")[0].strip()
    return a or "저자 미상"


def dept_match_for_kdc(kdc_num: int, branch: str) -> list:
    if kdc_num == 0:
        return ["공과대학", "사회과학대학", "자연과학대학"]
    if kdc_num == 1:
        return ["인문대학", "사회과학대학", "의생명과학대학"]
    if kdc_num == 3:
        return ["사회과학대학", "공과대학", "인문대학"]
    if kdc_num == 4:
        return ["자연과학대학", "공과대학", "의생명과학대학"]
    if kdc_num == 5:
        return ["공과대학", "의생명과학대학", "자연과학대학"]
    if kdc_num == 8:
        if "의생명" in str(branch):
            return ["의생명과학대학", "인문대학", "자연과학대학"]
        return ["인문대학", "사회과학대학", "공과대학", "자연과학대학", "의생명과학대학"]
    return ["인문대학", "사회과학대학"]


# 핵심 대표 도서별 맞춤형 상세 책 소개 오버라이드 (실제 줄거리/특징)
CUSTOM_INTROS = {
    "소년이 온다": "노벨문학상 수상 작가 한강의 대표 장편소설. 1980년 5월 광주에서 스러져간 소년 동호와 남겨진 이들의 기억을 시적이고 깊은 울림으로 그려낸 현대 한국문학의 기념비적 작품입니다.",
    "모순": "스물다섯 살 주인공 안진진이 쌍둥이 엄마와 이모의 극명하게 다른 삶을 지켜보며, 행복과 불행이 공존하는 인생의 모순 속에서 자신만의 답을 찾아가는 스테디셀러 성장소설입니다.",
    "절창": "독보적인 상상력과 치밀한 문장으로 사랑받는 구병모 작가의 화제작 장편소설. 상처와 언어, 존재의 경계를 날카롭게 파고드는 강렬한 서사를 담았습니다.",
    "급류": "열일곱 살 도담과 해솔, 거센 물살처럼 휘몰아치는 첫사랑과 상실, 그리고 성장의 기억을 섬세하게 담아낸 정대건 작가의 청춘 장편소설입니다.",
    "혼모노": "인간관계의 미묘한 균열과 일상의 아이러니를 예리하면서도 따뜻한 시선으로 포착해 20대 독자들의 뜨거운 공감을 얻은 성해나 작가의 소설집입니다.",
    "작별하지 않는다": "세 여성의 시선을 따라 제주 4·3의 비극과 잊히지 않는 사랑의 기억을 눈 내리는 풍경 속에 펼쳐낸 한강 작가의 장편소설입니다.",
    "채식주의자": "맨부커 국제상 수상작. 어느 날 갑자기 육식을 거부하기 시작한 영혜와 그녀를 둘러싼 가족의 균열을 통해 인간의 폭력성과 자유를 탐구합니다.",
    "종의 기원": "평범해 보이던 청년 유진이 새벽녘 피비린내 속에서 깨어나며 마주한 어둠의 본능을 치밀한 심리 서스펜스로 그려낸 정유정 작가의 스릴러입니다.",
    "물고기는 존재하지 않는다": "과학 전문 기자 룰루 밀러가 19세기 어류 분류학자의 집념과 몰락을 추적하며, 혼돈 속 삶의 질서와 존재의 의미를 되묻는 과학 논픽션이자 에세이입니다.",
    "돈의 심리학": "투자의 성패는 금융 지식이나 지능이 아니라 돈을 대하는 인간의 심리와 태도에 달려 있음을 20가지 명쾌한 스토리로 풀어낸 글로벌 경제 베스트셀러입니다.",
    "돈의 속성": "스스로 자산을 일군 저자가 돈의 인격체적 성질, 복리의 원리, 금융 문해력의 핵심을 구체적이고 직설적인 통찰로 정리한 재테크 스테디셀러입니다.",
    "자본주의": "EBS 다큐프라임 원작 도서. 우리가 매일 살아가는 자본주의 시스템에서 물가, 은행, 금융위기, 소비심리가 어떻게 작동하는지 쉽게 풀어냅니다.",
    "사랑의 기술": "사회심리학자 에리히 프롬이 ‘사랑은 빠지는 감정이 아니라 배워야 할 능동적 기술’임을 철학적·심리학적으로 통찰한 영원한 인문 고전입니다.",
    "불안": "알랭 드 보통이 현대인이 겪는 지위와 인정 욕구에서 비롯된 불안의 뿌리를 철학·예술·정치·기독교적 관점에서 따뜻하게 위로하며 해부합니다.",
    "싯다르타": "고귀한 브라만의 아들 싯다르타가 세속과 고행을 넘어 강물의 소리에 귀 기울이며 스스로 진리를 깨달아가는 헤르만 헤세의 영혼의 구도기입니다.",
    "프로젝트 헤일메리": "『마션』의 작가 앤디 위어가 선사하는 압도적 과학 SF 스릴러. 기억을 잃고 우주선에서 깨어난 과학교사 그레이스의 유쾌하고 치밀한 인류 구원 사투를 그립니다.",
    "수족관": "섬세한 문장과 서정적인 분위기로 입소문을 타며 부산대 의생명과학도서관과 전국 20대 독자들 사이에서 예약이 폭주하고 있는 장편소설입니다.",
    "투자에 대한 생각": "워런 버핏이 극찬한 투자 거장 하워드 막스의 20가지 핵심 투자 철학과 리스크 관리, 2차적 사고의 원칙을 담은 경제·투자 필독서입니다.",
    "디지털시대의 장서관리": "디지털 전환 시대 도서관의 장서 개발, 수서 정책, 데이터 기반 이용 평가 및 전자자원 관리 방법론을 체계적으로 정리한 문헌정보학 핵심서입니다.",
    "엔트로피": "열역학 제2법칙인 엔트로피의 법칙을 통해 현대 산업문명의 위기와 지속 가능한 미래 세계관을 통찰한 부산대생 대표 학제간 스테디셀러입니다.",
    "형사소송법": "부산대학교 법학도서관 대출 최상위 전공서. 형사절차의 기본 원리와 최신 판례를 체계적으로 정리한 법학 핵심 기본서입니다.",
    "세네카, 오늘을 빼앗기고 있는 당신에게": "고대 로마 스토아 철학자 세네카의 『인생의 짧음에 대하여』를 현대인의 시간 관리와 마음 챙김 관점으로 풀어낸 철학 에세이입니다.",
    "한국사 이상현상 연구원": "역사적 사건 속에 기묘한 미스터리와 상상력을 결합해 대학생 독자층에서 폭발적인 입소문을 얻고 있는 팩션 장편소설입니다.",
    "자연의 것들은 그저 자란다": "조급한 현대인의 삶 속에서 자연의 속도와 성장을 바라보며 다정한 위로를 건네는 힐링 에세이입니다.",
}


def build_catalog():
    pnu = pd.read_csv("data/processed/pnu_popular_clean.csv")
    unmet = pd.read_csv("data/raw/pnu/pnu_unmet_demand_check.csv")
    nat26 = pd.read_csv("data/processed/nat_20s_2026_clean.csv")

    pnu["isbn13_std"] = pnu["isbn13"].apply(lambda x: isbn10_to_13(str(x).replace(".0", "")))
    unmet["isbn13_std"] = unmet["isbn13"].apply(lambda x: isbn10_to_13(str(x).replace(".0", "")))
    pnu["hold_per_copy"] = np.where(pnu["total_copies"] > 0, pnu["hold_count"] / pnu["total_copies"], 0)

    books = []
    seen_titles = set()

    def add_book(rec):
        key = clean_title(rec["title"])[:14]
        if key in seen_titles or len(rec["isbn13"]) != 13:
            return False
        seen_titles.add(key)
        rec["id"] = f"bk_{len(books)+1:02d}"
        rec["coverBg"] = COVER_GRADIENTS[len(books) % len(COVER_GRADIENTS)]
        books.append(rec)
        return True

    # ------------------------------------------------------------------
    # 1. [서비스 1] 엄격 기준 자동 추가구매 8종 (전량대출 & 예약>=5 & 권당>=1.0)
    # ------------------------------------------------------------------
    strict = pnu[(pnu["available_copies"] == 0) & (pnu["hold_count"] >= 5) & (pnu["hold_per_copy"] >= 1.0)].sort_values("hold_count", ascending=False)
    for _, r in strict.iterrows():
        t_clean = clean_title(r["title"])
        kdc_n = int(r["kdc_major"]) if pd.notna(r["kdc_major"]) else 8
        auth = clean_author(r["author"])
        pub = str(r.get("publication") or "").strip()
        price = int(r["price_krw"]) if pd.notna(r["price_krw"]) else 18000
        intro = CUSTOM_INTROS.get(t_clean, f"{auth} 저자의 {KDC_NAMES.get(kdc_n, '교양')} 분야 화제작. 부산대학교 {r['primary_branch']}에서 현재 모든 복본이 대출 중일 정도로 학생들의 수요가 폭발하고 있는 핵심 인기 도서입니다.")
        alt_msg = None
        if "물고기는 존재하지" in t_clean:
            alt_msg = "✨ [분관 간 바로대출 안내] 의생명과학도서관(5권)은 전량 대출중·예약 5명이지만, 중앙도서관 소장본 1권은 현재 바로 대출 가능합니다!"

        add_book({
            "zone": "fasttrack",
            "season": "winter" if kdc_n in (1, 3) else "summer",
            "tag": f"🟡 자동 추가구매 대상 · 예약 {int(r['hold_count'])}명",
            "title": t_clean,
            "full_title": str(r["title"]),
            "author": auth,
            "publisher": pub[:28] if pub else "국내 단행본",
            "isbn13": r["isbn13_std"],
            "kdc_num": kdc_n,
            "kdc": KDC_NAMES.get(kdc_n, "800 문학"),
            "deptMatch": dept_match_for_kdc(kdc_n, r["primary_branch"]),
            "branch": str(r["primary_branch"]),
            "copies": int(r["total_copies"]),
            "available": int(r["available_copies"]),
            "holds": int(r["hold_count"]),
            "natRank": int(r["nat26_rank"]) if pd.notna(r.get("nat26_rank")) else None,
            "strictBuy": True,
            "addCopies": 2,
            "estBudget": price * 2,
            "altEditionMsg": alt_msg,
            "intro": intro,
            "dataReason": f"{r['primary_branch']} {int(r['total_copies'])}권 전량 대출중 · 예약 {int(r['hold_count'])}명(권당 {r['hold_per_copy']:.2f}명). 엄격 기준 충족 ➔ +2권({price*2:,}원) 자동 추가구매 상정 대상.",
            "previewPages": [
                f"【책 소개 & 데이터 기반 수서 현황】\n\n{intro}\n\n• 소장 분관: {r['primary_branch']} ({int(r['total_copies'])}권 전량 대출중 / 예약 {int(r['hold_count'])}명)\n• 엄격 기준 충족: 권당 대기 {r['hold_per_copy']:.2f}명 ≥ 1.0명 ➔ 복본 +2권({price*2:,}원) 자동 추가구매 상정!",
                f"【합법적 10% 미리보기 (출판사 공개 정보 & 부산대 e-Book 연동)】\n\n“{t_clean}”의 핵심 목차와 서문을 새벽별당 열람석에서 미리 살펴보세요.\n예약 후 7일 이내 도서관 실물 대출 완료 시 행동 포인트 +30P가 적립됩니다."
            ],
            "reviews": [
                {"user": "아미올빼미 (의생명)" if "의생명" in str(r["primary_branch"]) else "고요한 새벽별 (중앙)", "rating": 5, "text": f"예약이 {int(r['hold_count'])}명이나 밀려있어서 복본 추가되면 꼭 바로 빌려 읽고 싶어요!"}
            ]
        })

    # ------------------------------------------------------------------
    # 2. [행사 2] 기다리지 않고 바로 빌리는 '인기책 숨은 서가' (18권: 문학 10 + 비문학 8)
    # ------------------------------------------------------------------
    idle = unmet[(unmet["pnu_owned"] == True) & (unmet["pnu_copies"] >= 1) & (unmet["pnu_charged"] == 0)].copy()
    idle["kdc_num"] = idle["kdc_code"].astype(str).str.extract(r"(\d)").astype(float).fillna(8).astype(int)

    # 비문학 숨은 양서 먼저 최대 8권 + 문학 숨은 양서 10권
    idle_nonlit = idle[idle["kdc_num"] != 8].sort_values("nat_20s_loan_cnt", ascending=False)
    idle_lit = idle[idle["kdc_num"] == 8].sort_values("nat_20s_loan_cnt", ascending=False)

    def append_idle(df_sub, limit):
        cnt = 0
        for _, r in df_sub.iterrows():
            if cnt >= limit:
                break
            t_clean = clean_title(r["title"])
            kdc_n = int(r["kdc_num"])
            auth = clean_author(r["author"])
            pub = f"{r.get('publisher', '')} ({r.get('pub_year', '')})"
            intro = CUSTOM_INTROS.get(t_clean, f"{auth} 저자의 {KDC_NAMES.get(kdc_n, '교양')} 분야 인기작. 전국 20대 대출 {int(r['nat_rank'])}위({int(r['nat_20s_loan_cnt']):,}회)를 기록한 검증된 베스트셀러입니다.")
            alt_msg = None
            if t_clean == "모순":
                alt_msg = "✨ [서비스 1: 바로대출 안내] 중앙도서관 구판(13권)에는 예약 12명이 몰려 있지만, 이 신판(ISBN 9788998441012)은 5권이 대기 0초로 바로 대출 가능합니다!"
            elif t_clean == "절창":
                alt_msg = "✨ [분관 간 바로대출 팁] 의생명과학도서관에서는 예약 7명이 대기 중이지만, 중앙도서관 소장본 3권은 지금 바로 대출 가능합니다!"

            ok = add_book({
                "zone": "hidden",
                "season": "winter" if kdc_n in (1, 3) else "summer",
                "tag": f"🟢 바로 빌리는 숨은 서가 · 전국 20대 {int(r['nat_rank'])}위",
                "title": t_clean,
                "full_title": str(r["title"]),
                "author": auth,
                "publisher": pub[:30],
                "isbn13": r["isbn13_std"],
                "kdc_num": kdc_n,
                "kdc": KDC_NAMES.get(kdc_n, "800 문학"),
                "deptMatch": dept_match_for_kdc(kdc_n, "중앙도서관"),
                "branch": "중앙도서관 (즉시 대출 가능)",
                "copies": int(r["pnu_copies"]),
                "available": int(r["pnu_available"]),
                "holds": 0,
                "natRank": int(r["nat_rank"]),
                "strictBuy": False,
                "altEditionMsg": alt_msg,
                "intro": intro,
                "dataReason": f"전국 20대 인기대출 {int(r['nat_rank'])}위({int(r['nat_20s_loan_cnt']):,}회)이지만, 부산대 서가에 {int(r['pnu_copies'])}권이 전량 대기 중인 ‘숨은 인기책 141권’ 중 하나입니다.",
                "previewPages": [
                    f"【책 소개 (전국 20대 {int(r['nat_rank'])}위 · 대기 0명 바로 대출)】\n\n{intro}\n\n• 부산대 소장: {int(r['pnu_copies'])}권 전량 서가 대기 중 (오늘 바로 수령 가능!)\n• 출판 정보: {pub}",
                    f"【합법적 10% 미리보기 (출판사 공개 정보 & 부산대 e-Book 연동)】\n\n남들은 공공도서관에서 줄 서서 기다리는 전국 {int(r['nat_rank'])}위 인기 도서를, 지금 바로 부산대 도서관에서 기다림 없이 만나보세요."
                ],
                "reviews": [
                    {"user": "책넘기는 이끼 (사회대)", "rating": 5, "text": f"전국 {int(r['nat_rank'])}위 책인데 기다리지 않고 바로 빌릴 수 있어서 너무 좋았어요!"}
                ]
            })
            if ok:
                cnt += 1

    append_idle(idle_nonlit, 8)
    append_idle(idle_lit, 10)

    # ------------------------------------------------------------------
    # 3. [행사 1] 계절·분기별 20대 인기책 × 우리 과 필독서 (봄 6 / 여름 6 / 가을 6 / 겨울 6 = 24권)
    # ------------------------------------------------------------------
    season_rules = [
        ("spring", "🌸 봄(1분기·개강)", [0, 1, 4, 7], "새 학기 전공 적응 × 20대 철학·심리·자연 스테디셀러"),
        ("summer", "☀️ 여름(2분기·방학)", [8, 6, 9], "7월 문학 연중 최고 피크! 방학 정주행 20대 인기 소설·교양"),
        ("autumn", "🍁 가을(3분기·개강)", [5, 0, 3], "가을 학기 전공 심화(공학·의학·IT) × 사회과학 브릿지"),
        ("winter", "❄️ 겨울(4분기·방학)", [3, 1, 5], "1월 연중 최고 피크! 겨울방학 취업·경제·투자·자기계발"),
    ]

    for s_key, s_label, pref_kdcs, s_desc in season_rules:
        added_s = 0
        # 1) 해당 분기 선호 KDC에 속하는 부산대 인기대출 도서에서 6권 엄선
        cand = pnu[pnu["kdc_major"].isin(pref_kdcs)].sort_values(by=["charge_cnt_total", "available_copies"], ascending=[False, False])
        for _, r in cand.iterrows():
            if added_s >= 6:
                break
            t_clean = clean_title(r["title"])
            kdc_n = int(r["kdc_major"]) if pd.notna(r["kdc_major"]) else 3
            auth = clean_author(r["author"])
            pub = str(r.get("publication") or "").strip()
            intro = CUSTOM_INTROS.get(t_clean, f"{auth} 저자의 {KDC_NAMES.get(kdc_n, '전공')} 핵심 도서. 부산대 {r['primary_branch']} 재학생들이 꾸준히 대출하는 검증된 필독·교양 스테디셀러입니다.")
            ok = add_book({
                "zone": "seasonal",
                "season": s_key,
                "tag": f"{s_label} 전시 · {r['primary_branch']}",
                "title": t_clean,
                "full_title": str(r["title"]),
                "author": auth,
                "publisher": pub[:28] if pub else "국내 단행본",
                "isbn13": r["isbn13_std"],
                "kdc_num": kdc_n,
                "kdc": KDC_NAMES.get(kdc_n, "300 사회과학"),
                "deptMatch": dept_match_for_kdc(kdc_n, r["primary_branch"]),
                "branch": str(r["primary_branch"]),
                "copies": int(r["total_copies"]) if pd.notna(r["total_copies"]) else 2,
                "available": int(r["available_copies"]) if pd.notna(r["available_copies"]) else 1,
                "holds": int(r["hold_count"]) if pd.notna(r["hold_count"]) else 0,
                "natRank": int(r["nat26_rank"]) if pd.notna(r.get("nat26_rank")) else None,
                "strictBuy": False,
                "altEditionMsg": None,
                "intro": intro,
                "dataReason": f"[{s_label}] {s_desc}. 부산대 {r['primary_branch']} 최근 인기대출 {int(r['charge_cnt_total'])}회 기록.",
                "previewPages": [
                    f"【{s_label} 맞춤형 온라인 북큐레이션】\n\n{intro}\n\n• 선정 배경: {s_desc}\n• 부산대 소장: {r['primary_branch']} (총 {int(r['total_copies'])}권 중 {int(r['available_copies'])}권 대출 가능)",
                    f"【합법적 10% 미리보기 (출판사 공개 정보 & 부산대 e-Book 연동)】\n\n“{t_clean}”의 핵심 요지와 목차를 확인하고, 마음에 드시면 온라인 예약 후 7일 이내 도서관에서 실물 대출하여 +30P를 받아보세요."
                ],
                "reviews": [
                    {"user": f"밤새는 부산대생 ({dept_match_for_kdc(kdc_n, r['primary_branch'])[0]})", "rating": 5, "text": f"{s_label} 시즌에 딱 어울리는 책이라 추천받고 바로 빌렸습니다!"}
                ]
            })
            if ok:
                added_s += 1

    # 혹시 50권 미만이면 부산대 인기대출 상위에서 보충
    if len(books) < 50:
        seasons_cycle = ["spring", "summer", "autumn", "winter"]
        s_labels = {"spring": "🌸 봄(1분기·개강)", "summer": "☀️ 여름(2분기·방학)", "autumn": "🍁 가을(3분기·개강)", "winter": "❄️ 겨울(4분기·방학)"}
        for _, r in pnu.sort_values("charge_cnt_total", ascending=False).iterrows():
            if len(books) >= 50:
                break
            t_clean = clean_title(r["title"])
            kdc_n = int(r["kdc_major"]) if pd.notna(r["kdc_major"]) else 3
            s_key = seasons_cycle[len(books) % 4]
            auth = clean_author(r["author"])
            add_book({
                "zone": "seasonal",
                "season": s_key,
                "tag": f"{s_labels[s_key]} 전시 · {r['primary_branch']}",
                "title": t_clean,
                "full_title": str(r["title"]),
                "author": auth,
                "publisher": str(r.get("publication") or "국내 단행본")[:28],
                "isbn13": r["isbn13_std"],
                "kdc_num": kdc_n,
                "kdc": KDC_NAMES.get(kdc_n, "300 사회과학"),
                "deptMatch": dept_match_for_kdc(kdc_n, r["primary_branch"]),
                "branch": str(r["primary_branch"]),
                "copies": int(r["total_copies"]) if pd.notna(r["total_copies"]) else 2,
                "available": int(r["available_copies"]) if pd.notna(r["available_copies"]) else 1,
                "holds": int(r["hold_count"]) if pd.notna(r["hold_count"]) else 0,
                "natRank": int(r["nat26_rank"]) if pd.notna(r.get("nat26_rank")) else None,
                "strictBuy": False,
                "altEditionMsg": None,
                "intro": CUSTOM_INTROS.get(t_clean, f"{auth} 저자의 {KDC_NAMES.get(kdc_n, '전공')} 인기 도서. 부산대학교 {r['primary_branch']}에서 학생들이 활발하게 대출하는 추천 장서입니다."),
                "dataReason": f"[{s_labels[s_key]}] 부산대 {r['primary_branch']} 인기대출 {int(r['charge_cnt_total'])}회 기록.",
                "previewPages": [
                    f"【{s_labels[s_key]} 추천 도서】\n\n{auth} 저 · {KDC_NAMES.get(kdc_n, '교양')}.\n부산대 {r['primary_branch']} 소장 ({int(r['total_copies'])}권 중 {int(r['available_copies'])}권 대출 가능).",
                    "【합법적 미리보기 (출판사 공개 정보 & 부산대 e-Book 연동)】\n\n온라인 새벽별당 열람석에 앉아 책의 주요 목차와 서문을 편안하게 살펴보세요."
                ],
                "reviews": [{"user": "새벽별당 이용자", "rating": 5, "text": "추천 서가에서 보고 알게 된 좋은 책입니다."}]
            })

    out_path = os.path.join("data", "processed", "books_50_catalog.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(books, f, ensure_ascii=False, indent=2)

    from collections import Counter
    print(f"✓ 총 {len(books)}권 실측 카탈로그 생성 완료 -> {out_path}")
    print("  구역별:", Counter(b["zone"] for b in books))
    print("  계절별(seasonal):", Counter(b["season"] for b in books if b["zone"] == "seasonal"))
    print("  KDC별:", Counter(b["kdc"] for b in books))


if __name__ == "__main__":
    build_catalog()
