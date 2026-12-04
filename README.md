# 도서관 장서 대출 데이터 비교 분석 및 수서 최적화 프로젝트 (전국 vs 부산대학교 도서관)

국립중앙도서관이 운영하는 **도서관정보나루(Data4Library)의 전국 인기대출도서 데이터(전체 및 20대 청년층)**와 **부산대학교 도서관의 대출·장서 데이터**를 비교 분석하여, 대중 독서 트렌드와 대학도서관의 특수성을 규명하고 **데이터 기반 맞춤형 수서(도서 구입) 최적화 방안**을 도출하는 프로젝트입니다.

- **🏆 최종 종합 보고서 (전체 통합본 — 실측분석·예측·백테스팅·A/B테스트·4대제안·온라인 새벽별당 3D)**: [docs/00_최종_종합보고서_부산대도서관_수서최적화_및_온라인새벽별당3D.md](./docs/00_최종_종합보고서_부산대도서관_수서최적화_및_온라인새벽별당3D.md)
- 🌌 **3D 프로토타입 라이브 시연 (《온라인 새벽별당 3D》)**: [saebyeok-byeoldang.html](https://openminded0805-create.github.io/pnu-library-acquisition-optimization/saebyeok-byeoldang.html)
- 상세 연구 계획서 (Phase 1 — 분석 설계): [docs/01_데이터분석_계획보고서.md](./docs/01_데이터분석_계획보고서.md)
- 프로젝트 확장 계획서 (Phase 2 — 인사이트·예측모델·A/B테스트·행사 및 서비스 제안): [docs/02_인사이트_예측모델_AB테스트_행사서비스제안_확장계획서.md](./docs/02_인사이트_예측모델_AB테스트_행사서비스제안_확장계획서.md)
- **최종 실제 데이터 분석 결과 보고서 (Phase 3 — 실측 EDA·예측모델·백테스팅·제안)**: [docs/03_실제데이터_분석결과_보고서.md](./docs/03_실제데이터_분석결과_보고서.md)
- **실측 데이터 기반 4대 제안 고도화 보고서 (Phase 4 — 직관적 네이밍·구체 실행안)**: [docs/05_실측데이터기반_4대제안_고도화_보고서.md](./docs/05_실측데이터기반_4대제안_고도화_보고서.md)
- **신규 서비스 기획안 (《온라인 새벽별당 3D》)**: [docs/04_서비스기획안_온라인새벽별당3D.md](./docs/04_서비스기획안_온라인새벽별당3D.md)

---

## 프로젝트 폴더 구조 (Directory Structure)

전국 데이터(`national`)와 부산대학교 도서관 데이터(`pnu`)를 체계적으로 분리하여 관리하고, 수집 ➔ 전처리 ➔ 비교 EDA ➔ 수서 최적화까지 단계별로 진행할 수 있도록 구성된 폴더 구조입니다.

```text
데이터중간대체과제/
│
├── README.md                              # 프로젝트 전체 개요 및 폴더 구조 안내서
├── requirements.txt                       # 분석용 파이썬 패키지 목록
├── .env.example                           # (선택) 도서관정보나루 API 인증키 설정 파일
│
├── data/                                  # [1. 데이터 저장소]
│   ├── raw/                               #   - 다운로드한 원본 CSV 보관 (직접 수정 금지)
│   │   ├── national/                      #     [전국: 도서관정보나루 / 국립중앙도서관 연계]
│   │   │   ├── nat_popular_all.csv        #       · 전국 인기대출도서 (전체 연령)
│   │   │   ├── nat_popular_20s.csv        #       · 전국 인기대출도서 (20대 청년층 - 부산대 비교용)
│   │   │   └── nat_holdings_kdc.csv       #       · 전국 공공도서관 주제별 장서 통계
│   │   └── pnu/                           #     [부산대: 부산대학교 도서관 / RINFO 통계]
│   │       ├── pnu_popular_loans.csv      #       · 부산대 도서관 인기대출도서 목록
│   │       └── pnu_holdings_stats.csv     #       · 부산대 주제별 소장 장서 및 연간 수서 통계
│   │
│   ├── interim/                           #   - 중간 정제 데이터 (KDC/DDC 분류 통일, 결측치 처리본)
│   └── processed/                         #   - 최종 분석용 마스터 데이터셋
│       ├── merged_comparison_master.csv   #     · 전국 vs 전국20대 vs 부산대 통합 비교 테이블
│       └── pnu_supply_demand_gap.csv      #     · 부산대 KDC별 장서비중 vs 대출비중(수서불균형) 테이블
│
├── notebooks/                             # [2. 단계별 분석 노트북 (Jupyter)]
│   ├── 01_data_collection.ipynb           #   - Step 1: CSV 로드 확인 및 (필요시) Open API 추가 수집
│   ├── 02_preprocessing_kdc_map.ipynb     #   - Step 2: 전국·부산대 컬럼 통일, KDC 분류 매핑, 파생변수 생성
│   ├── 03_eda_national_vs_pnu.ipynb       #   - Step 3: [비교 EDA] 전국(전체/20대) vs 부산대 대출 패턴 비교 시각화
│   └── 04_acquisition_optimization.ipynb  #   - Step 4: [수서 최적화] 수서 불균형 지수, IPA 매트릭스, 복본 추천 도출
│
├── src/                                   # [3. 재사용 파이썬 모듈]
│   ├── collect/                           #   - API 수집 또는 웹 표 추출 보조 스크립트
│   ├── preprocess/                        #   - KDC/DDC 분류기호 파싱 및 ISBN 정제 함수
│   ├── analysis/                          #   - 수서 불균형(Gap) 계산 및 미충족 수요 탐지 함수
│   └── visualization/                     #   - 한글 폰트 설정 및 전국 vs 부산대 비교 차트 템플릿
│
├── outputs/                               # [4. 보고서 삽입용 결과물]
│   ├── figures/                           #   - 비교 그래프, 히트맵, IPA 4분면 매트릭스 이미지 (.png)
│   └── tables/                            #   - 주제별 최적 수서 예산 재배분표, 복본 추천 도서 리스트 (.csv)
│
└── docs/                                  # [5. 문서 및 보고서]
    └── 01_데이터분석_계획보고서.md         #   - 데이터분석 계획 보고서
```
