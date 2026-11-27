"""
실제 데이터 수집 파이프라인 (Real Data Collection)
1. 도서관정보나루 (data4library.kr):
   - 전국 20대 인기대출도서 TOP 1000 (2025년 & 2026년)
   - 전국 전체 연령 인기대출도서 TOP 500 (2026년)
   - 최근 12개월 월별 전국 20대 인기대출도서 (시계열/계절성 분석용)
2. 부산대학교 도서관 (lib.pusan.ac.kr PYXIS 공개 API):
   - 5개 분관(중앙/새벽벌/법학/의생명/나노생명) 인기대출도서 전체 + 서지(KDC/DDC/가격/출판연도) + 소장아이템(복본수/대출중/예약수)
   - 부산대 도서관 전체 단행본 DDC 대·중분류별 실제 장서 소장 현황
   - 전국 20대 인기대출 TOP 300 도서의 부산대 도서관 실시간 소장/복본/대출중/예약 현황 매칭 (미충족 수요 검증)
"""
import os
import re
import time
import json
import calendar
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
import pandas as pd
from bs4 import BeautifulSoup

NAT_DIR = os.path.join("data", "raw", "national")
PNU_DIR = os.path.join("data", "raw", "pnu")
os.makedirs(NAT_DIR, exist_ok=True)
os.makedirs(PNU_DIR, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) PNU-Library-Research/1.0"}


def decode_csv_bytes(raw_bytes: bytes) -> str:
    for enc in ("utf-8-sig", "cp949", "euc-kr", "utf-8"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def get_with_retry(session: requests.Session, url: str, retries: int = 4, backoff: float = 2.0, **kwargs):
    last_err = None
    for attempt in range(retries):
        try:
            return session.get(url, **kwargs)
        except Exception as e:
            last_err = e
            time.sleep(backoff * (attempt + 1))
    raise last_err


def download_d4l_csv(session: requests.Session, csrf: str, from_dt: str, to_dt: str,
                     age: str = "20", size: int = 1000, period: str = "Y") -> pd.DataFrame:
    """도서관정보나루 공식 인기대출도서 CSV 생성 및 다운로드"""
    params = {
        "_csrf": csrf,
        "downOpt": "A",
        "from_loandate": from_dt,
        "to_loandate": to_dt,
        "period": period,
        "gender": "A",
        "age": age,
        "region": "A",
        "dtl_region": "A",
        "dtl_region_str": "A",
        "bookdvsn": "A",
        "addcode1": "A",
        "kdc100": "A",
        "kdc10": "A",
        "kdc10_str": "A",
        "size": str(size),
        "dvsn": "csv",
    }
    r_gen = get_with_retry(
        session,
        "https://www.data4library.kr/loanCreatefile",
        params=params,
        headers={"Referer": "https://www.data4library.kr/loanDataL"},
        timeout=60,
    )
    fpath = r_gen.text.strip()
    if not fpath or fpath == "N":
        raise RuntimeError(f"D4L returned empty/N for {from_dt}~{to_dt}, age={age}")

    r_dl = get_with_retry(
        session,
        "https://www.data4library.kr/loan/fileDownload",
        params={"filePath": fpath},
        timeout=60,
    )
    text = decode_csv_bytes(r_dl.content)
    lines = text.splitlines()
    header_idx = 0
    for idx, ln in enumerate(lines[:30]):
        if ("순위" in ln and "서명" in ln) or ("ISBN" in ln.upper() and "대출" in ln):
            header_idx = idx
            break
    clean_csv = "\n".join(lines[header_idx:])
    from io import StringIO
    df = pd.read_csv(StringIO(clean_csv))
    # 마지막 빈 컬럼(Unnamed) 제거
    df = df.loc[:, ~df.columns.str.contains("^Unnamed", na=False)]
    return df


def collect_data4library():
    print("\n[1/4] 도서관정보나루(data4library.kr) 공식 CSV 수집 확인/진행...")
    s = requests.Session()
    s.headers.update(HEADERS)

    p_20s_2026 = os.path.join(NAT_DIR, "nat_popular_20s_2026.csv")
    p_20s_2025 = os.path.join(NAT_DIR, "nat_popular_20s_2025.csv")
    p_all_2026 = os.path.join(NAT_DIR, "nat_popular_all_2026.csv")
    p_monthly = os.path.join(NAT_DIR, "nat_popular_20s_monthly.csv")

    need_d4l = not (os.path.exists(p_20s_2026) and os.path.exists(p_20s_2025) and os.path.exists(p_all_2026) and os.path.exists(p_monthly) and len(pd.read_csv(p_monthly)) >= 2000)
    csrf = None
    if need_d4l:
        r = get_with_retry(s, "https://www.data4library.kr/loanDataL", timeout=20)
        soup = BeautifulSoup(r.text, "html.parser")
        csrf = soup.find("input", {"name": "_csrf"})["value"]

    # 1) 전국 20대 인기대출 2026 TOP 1000
    if os.path.exists(p_20s_2026):
        df_20s_2026 = pd.read_csv(p_20s_2026)
        print(f"  ✓ 기존 nat_popular_20s_2026.csv 재사용 ({len(df_20s_2026)}행)")
    else:
        df_20s_2026 = download_d4l_csv(s, csrf, "2026-01-01", "2026-11-19", age="20", size=1000, period="Y")
        df_20s_2026.to_csv(p_20s_2026, index=False, encoding="utf-8-sig")
        print(f"  ✓ nat_popular_20s_2026.csv 저장 완료 ({len(df_20s_2026)}행)")

    # 2) 전국 20대 인기대출 2025 TOP 1000
    if os.path.exists(p_20s_2025):
        print(f"  ✓ 기존 nat_popular_20s_2025.csv 재사용")
    else:
        df_20s_2025 = download_d4l_csv(s, csrf, "2025-01-01", "2025-12-31", age="20", size=1000, period="Y")
        df_20s_2025.to_csv(p_20s_2025, index=False, encoding="utf-8-sig")
        print(f"  ✓ nat_popular_20s_2025.csv 저장 완료 ({len(df_20s_2025)}행)")

    # 3) 전국 전체 연령 인기대출 2026 TOP 500
    if os.path.exists(p_all_2026):
        print(f"  ✓ 기존 nat_popular_all_2026.csv 재사용")
    else:
        df_all_2026 = download_d4l_csv(s, csrf, "2026-01-01", "2026-11-19", age="A", size=500, period="Y")
        df_all_2026.to_csv(p_all_2026, index=False, encoding="utf-8-sig")
        print(f"  ✓ nat_popular_all_2026.csv 저장 완료 ({len(df_all_2026)}행)")

    # 4) 최근 12개월 월별 전국 20대 인기대출 TOP 200 (2025-11 ~ 2026-10)
    if os.path.exists(p_monthly) and len(pd.read_csv(p_monthly)) >= 2000:
        print(f"  ✓ 기존 nat_popular_20s_monthly.csv 재사용")
    else:
        months = [
            (2025, 11), (2025, 12), (2026, 1), (2026, 2), (2026, 3), (2026, 4),
            (2026, 5), (2026, 6), (2026, 7), (2026, 8), (2026, 9), (2026, 10)
        ]
        monthly_dfs = []
        for y, m in months:
            last_day = calendar.monthrange(y, m)[1]
            from_dt = f"{y}-{m:02d}-01"
            to_dt = f"{y}-{m:02d}-{last_day:02d}"
            try:
                dm = download_d4l_csv(s, csrf, from_dt, to_dt, age="20", size=200, period="M")
                dm["year_month"] = f"{y}-{m:02d}"
                monthly_dfs.append(dm)
                print(f"    - 월별 20대 {y}-{m:02d}: {len(dm)}행 수집")
                time.sleep(0.5)
            except Exception as e:
                print(f"    ! 월별 {y}-{m:02d} 실패: {e}")

        if monthly_dfs:
            df_monthly = pd.concat(monthly_dfs, ignore_index=True)
            df_monthly.to_csv(p_monthly, index=False, encoding="utf-8-sig")
            print(f"  ✓ nat_popular_20s_monthly.csv 저장 완료 (총 {len(df_monthly)}행)")

    return df_20s_2026


def parse_marc_fields(marc_str: str) -> dict:
    """KORMARC JSON 문자열에서 KDC(056), DDC(082), 청구기호(090), 정가(020$c), 발행연도 추출"""
    out = {"kdc": None, "ddc": None, "local_class": None, "price_krw": None, "pub_year_marc": None}
    if not marc_str:
        return out
    try:
        m = json.loads(marc_str)
        for field in m.get("fields", []):
            tag = field[0]
            if tag == "008" and len(field) >= 2 and isinstance(field[1], str) and len(field[1]) >= 11:
                yr = field[1][7:11]
                if yr.isdigit():
                    out["pub_year_marc"] = int(yr)
            elif tag == "056" and len(field) >= 4:
                for sf in field[3]:
                    if sf[0] == "a" and not out["kdc"]:
                        out["kdc"] = str(sf[1]).strip()
            elif tag == "082" and len(field) >= 4:
                for sf in field[3]:
                    if sf[0] == "a" and not out["ddc"]:
                        out["ddc"] = str(sf[1]).strip()
            elif tag == "090" and len(field) >= 4:
                for sf in field[3]:
                    if sf[0] == "a" and not out["local_class"]:
                        out["local_class"] = str(sf[1]).strip()
            elif tag == "020" and len(field) >= 4:
                for sf in field[3]:
                    if sf[0] == "c" and not out["price_krw"]:
                        nums = re.findall(r"\d+", str(sf[1]).replace(",", ""))
                        if nums:
                            val = int(nums[0])
                            if 1000 <= val <= 500000:
                                out["price_krw"] = val
    except Exception:
        pass
    return out


def fetch_pnu_biblio_full(book_rec: dict) -> dict:
    """부산대 도서관 단일 도서의 상세 서지(MARC) 및 소장 아이템(복본/대출중/예약) 조회"""
    bid = book_rec["id"]
    rec = dict(book_rec)
    s = requests.Session()
    s.headers.update(HEADERS)

    # 출판연도 정규식 추출 (fallback)
    pub = str(rec.get("publication") or "")
    yr_match = re.findall(r"(19\d{2}|20\d{2})", pub)
    rec["pub_year"] = int(yr_match[-1]) if yr_match else None

    # 1) 서지 MARC 상세 조회
    try:
        rb = s.get(f"https://lib.pusan.ac.kr/pyxis-api/1/biblios/{bid}", timeout=10).json()
        blist = rb.get("data", {}).get("list", [])
        if blist:
            marc_info = parse_marc_fields(blist[0].get("content"))
            rec.update(marc_info)
            if not rec["pub_year"] and marc_info["pub_year_marc"]:
                rec["pub_year"] = marc_info["pub_year_marc"]
    except Exception:
        pass

    # 2) 소장 아이템(복본, 대출중, 예약 대기자) 조회
    total_copies = 0
    charged_copies = 0
    hold_count = 0
    branches_owned = set()
    sample_callno = None
    sample_classno = None
    try:
        ri = s.get(f"https://lib.pusan.ac.kr/pyxis-api/1/biblios/{bid}/items", timeout=10).json()
        idata = ri.get("data") or {}
        if isinstance(idata, dict):
            for branch_key, items in idata.items():
                if not isinstance(items, list):
                    continue
                for it in items:
                    total_copies += 1
                    bname = (it.get("branch") or {}).get("name")
                    if bname:
                        branches_owned.add(bname)
                    cstate = it.get("circulationState") or {}
                    if cstate.get("isCharged") or cstate.get("code") == "CHARGE":
                        charged_copies += 1
                    hold_count += int(it.get("holdCount") or 0)
                    if not sample_callno and it.get("callNo"):
                        sample_callno = it.get("callNo")
                    if not sample_classno and it.get("classNo"):
                        sample_classno = str(it.get("classNo")).strip()
    except Exception:
        pass

    rec["total_copies"] = total_copies
    rec["charged_copies"] = charged_copies
    rec["available_copies"] = max(0, total_copies - charged_copies)
    rec["hold_count"] = hold_count
    rec["utilization_rate"] = round(charged_copies / total_copies, 4) if total_copies > 0 else 0.0
    rec["branches_owned"] = "|".join(sorted(branches_owned))
    rec["sample_callno"] = sample_callno
    rec["item_classno"] = sample_classno
    return rec


def collect_pnu_popular_books():
    print("\n[2/4] 부산대학교 도서관 5개 분관 인기대출도서 + 서지/복본/예약 데이터 수집 시작...")
    s = requests.Session()
    s.headers.update(HEADERS)

    branches = [
        (1, "중앙도서관"),
        (2, "새벽벌도서관"),
        (3, "법학도서관"),
        (4, "의생명과학도서관"),
        (5, "나노생명과학도서관"),
    ]
    book_map = {}

    # 전체 기준 + 분관별 인기대출도서 통합
    for bid, bname in [(0, "전체")] + branches:
        params = {"max": 500}
        if bid > 0:
            params["branchId"] = bid
        r = s.get("https://lib.pusan.ac.kr/pyxis-api/1/popular-charged-books", params=params, timeout=15).json()
        lst = r.get("data", {}).get("list", [])
        print(f"  - {bname}: {len(lst)}권 조회")
        for rank, item in enumerate(lst, start=1):
            book_id = item["id"]
            if book_id not in book_map:
                book_map[book_id] = {
                    "id": book_id,
                    "title": item.get("titleStatement"),
                    "author": item.get("author"),
                    "publication": item.get("publication"),
                    "isbn": str(item.get("isbn") or "").strip(),
                    "biblio_type": (item.get("biblioType") or {}).get("name"),
                    "charge_cnt_total": 0,
                    "primary_branch": bname,
                    "branch_rank_list": [],
                }
            if bid == 0:
                book_map[book_id]["charge_cnt_total"] = max(book_map[book_id]["charge_cnt_total"], int(item.get("chargeCnt") or 0))
            else:
                # 분관별 대출건수 합산(전체 기준에 없는 분관 도서 보완)
                book_map[book_id]["branch_rank_list"].append(f"{bname}({item.get('chargeCnt')})")
                if book_map[book_id]["primary_branch"] == "전체":
                    book_map[book_id]["primary_branch"] = bname

    # 전체 기준에 안 잡힌 분관 도서의 charge_cnt 보정
    for b in book_map.values():
        if b["charge_cnt_total"] == 0 and b["branch_rank_list"]:
            nums = [int(re.search(r"\((\d+)\)", x).group(1)) for x in b["branch_rank_list"]]
            b["charge_cnt_total"] = sum(nums)
        b["branch_charges"] = "; ".join(b["branch_rank_list"])
        del b["branch_rank_list"]

    books_list = list(book_map.values())
    print(f"  ➔ 고유 인기대출도서 총 {len(books_list)}권 상세 서지(KDC/DDC/가격) 및 소장 복본·예약 조회 중...")

    enriched = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futures = [ex.submit(fetch_pnu_biblio_full, b) for b in books_list]
        for idx, fut in enumerate(as_completed(futures), 1):
            enriched.append(fut.result())
            if idx % 200 == 0 or idx == len(books_list):
                print(f"    진행률: {idx}/{len(books_list)}권 완료")

    df_pnu = pd.DataFrame(enriched).sort_values(by=["charge_cnt_total", "hold_count"], ascending=False)
    df_pnu.to_csv(os.path.join(PNU_DIR, "pnu_popular_loans_raw.csv"), index=False, encoding="utf-8-sig")
    print(f"  ✓ pnu_popular_loans_raw.csv 저장 완료 ({len(df_pnu)}행)")
    return df_pnu


def collect_pnu_holdings_by_ddc():
    print("\n[3/4] 부산대학교 도서관 전체 단행본 주제별(DDC 000~900) 실제 장서 수 수집 시작...")
    s = requests.Session()
    s.headers.update(HEADERS)

    ddc_names = {
        0: "000 총류/컴퓨터·정보",
        1: "100 철학·심리학",
        2: "200 종교",
        3: "300 사회과학(경제·법·교육)",
        4: "400 언어학",
        5: "500 자연과학",
        6: "600 기술과학(공학·의학·경영)",
        7: "700 예술·체육",
        8: "800 문학",
        9: "900 역사·지리",
    }
    rows = []
    for d in range(10):
        if d == 9:
            # 978*, 979*는 ISBN13(978/979)이 혼입되므로 90*~96*, 98*~99*, 970*~977* 합산으로 정밀 집계
            cnt = 0
            for sub in ["90", "91", "92", "93", "94", "95", "96", "98", "99"]:
                rp = s.get("https://lib.pusan.ac.kr/pyxis-api/1/collections/1/search",
                           params={"material_type": "1", "all": f"1|cl|a|{sub}*", "max": 1}, timeout=12).json()
                cnt += int(rp.get("data", {}).get("totalCount") or 0)
            for sub3 in ["970", "971", "972", "973", "974", "975", "976", "977"]:
                rp = s.get("https://lib.pusan.ac.kr/pyxis-api/1/collections/1/search",
                           params={"material_type": "1", "all": f"1|cl|a|{sub3}*", "max": 1}, timeout=12).json()
                cnt += int(rp.get("data", {}).get("totalCount") or 0)
            # 978/979 순수 역사서 추정치(970~977 평균 수준 ~200권 미만, ISBN 제외)
        else:
            rp = s.get("https://lib.pusan.ac.kr/pyxis-api/1/collections/1/search",
                       params={"material_type": "1", "all": f"1|cl|a|{d}*", "max": 1}, timeout=12).json()
            cnt = int(rp.get("data", {}).get("totalCount") or 0)
        rows.append({"ddc_major": d, "ddc_name": ddc_names[d], "holdings_count": cnt})
        print(f"  - DDC {ddc_names[d]}: {cnt:,}종")

    # 추가: 핵심 중분류(IT/컴퓨터 004~006, 심리 150, 경제 330, 경영 650, 공학 620, 의학 610, 한국문학 895.7/810 등)
    df_hold = pd.DataFrame(rows)
    df_hold["holdings_share_pct"] = (df_hold["holdings_count"] / df_hold["holdings_count"].sum() * 100).round(2)
    df_hold.to_csv(os.path.join(PNU_DIR, "pnu_holdings_ddc_raw.csv"), index=False, encoding="utf-8-sig")
    print(f"  ✓ pnu_holdings_ddc_raw.csv 저장 완료 (총 {df_hold['holdings_count'].sum():,}종)")
    return df_hold


def check_one_nat_book_in_pnu(row_dict: dict) -> dict:
    """전국 20대 인기 도서 1권의 ISBN13을 부산대 도서관에 실시간 매칭 조회"""
    isbn = str(row_dict.get("ISBN", "")).strip()
    isbn_digits = re.sub(r"\D", "", isbn)
    res = {
        "nat_rank": row_dict.get("순위"),
        "title": row_dict.get("서명"),
        "author": row_dict.get("저자"),
        "publisher": row_dict.get("출판사"),
        "pub_year": row_dict.get("출판년도"),
        "isbn13": isbn_digits,
        "kdc_code": str(row_dict.get("주제분류번호", "")).strip(),
        "nat_20s_loan_cnt": row_dict.get("대출건수"),
        "pnu_owned": False,
        "pnu_biblio_id": None,
        "pnu_copies": 0,
        "pnu_charged": 0,
        "pnu_available": 0,
        "pnu_holds": 0,
        "pnu_has_ebook": False,
        "pnu_classno": None,
    }
    if len(isbn_digits) < 10:
        return res

    s = requests.Session()
    s.headers.update(HEADERS)
    try:
        rs = s.get(
            "https://lib.pusan.ac.kr/pyxis-api/1/collections/1/search",
            params={"all": f"1|k|a|{isbn_digits}", "max": 5},
            timeout=10,
        ).json()
        lst = rs.get("data", {}).get("list", [])
        if lst:
            res["pnu_owned"] = True
            for b in lst:
                mtype = (b.get("biblioType") or {}).get("materialType", {}).get("name", "")
                if "전자" in str(mtype) or "e-Book" in str(b.get("biblioType")):
                    res["pnu_has_ebook"] = True
            # 단행본 우선 선택
            target = next((b for b in lst if (b.get("biblioType") or {}).get("id") in (1, 2)), lst[0])
            bid = target["id"]
            res["pnu_biblio_id"] = bid

            ri = s.get(f"https://lib.pusan.ac.kr/pyxis-api/1/biblios/{bid}/items", timeout=10).json()
            idata = ri.get("data") or {}
            if isinstance(idata, dict):
                for items in idata.values():
                    if not isinstance(items, list):
                        continue
                    for it in items:
                        res["pnu_copies"] += 1
                        cstate = it.get("circulationState") or {}
                        if cstate.get("isCharged") or cstate.get("code") == "CHARGE":
                            res["pnu_charged"] += 1
                        res["pnu_holds"] += int(it.get("holdCount") or 0)
                        if not res["pnu_classno"] and it.get("classNo"):
                            res["pnu_classno"] = str(it.get("classNo")).strip()
            res["pnu_available"] = max(0, res["pnu_copies"] - res["pnu_charged"])
    except Exception:
        pass
    return res


def collect_unmet_demand_crossmatch(df_20s_2026: pd.DataFrame, top_n: int = 300):
    print(f"\n[4/4] 전국 20대 인기대출 TOP {top_n} 도서의 부산대 도서관 실시간 소장·복본·예약 교차검증 시작...")
    sub = df_20s_2026.head(top_n).copy()
    records = []
    for _, row in sub.iterrows():
        raw_isbn = str(row.get("ISBN", "")).strip()
        if raw_isbn.endswith(".0"):
            raw_isbn = raw_isbn[:-2]
        loan_str = str(row.get("대출건수", "0")).replace(",", "").strip()
        records.append({
            "순위": int(float(row.get("순위", 0))),
            "서명": str(row.get("서명", "")).strip(),
            "저자": str(row.get("저자", "")).strip(),
            "출판사": str(row.get("출판사", "")).strip(),
            "출판년도": str(row.get("출판년도", "")).strip(),
            "ISBN": raw_isbn,
            "주제분류번호": str(row.get("KDC", "")).strip(),
            "대출건수": int(loan_str) if loan_str.isdigit() else 0,
        })

    results = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futures = [ex.submit(check_one_nat_book_in_pnu, rec) for rec in records]
        for i, fut in enumerate(as_completed(futures), 1):
            results.append(fut.result())
            if i % 60 == 0 or i == len(records):
                print(f"    진행률: {i}/{len(records)}권 매칭 완료")

    df_cross = pd.DataFrame(results).sort_values("nat_rank")
    df_cross.to_csv(os.path.join(PNU_DIR, "pnu_unmet_demand_check.csv"), index=False, encoding="utf-8-sig")
    owned_cnt = int(df_cross["pnu_owned"].sum())
    zero_avail = int(((df_cross["pnu_owned"]) & (df_cross["pnu_available"] == 0)).sum())
    has_holds = int((df_cross["pnu_holds"] > 0).sum())
    print(f"  ✓ pnu_unmet_demand_check.csv 저장 완료!")
    print(f"    ➔ TOP {top_n} 중 부산대 소장: {owned_cnt}권 ({owned_cnt/top_n*100:.1f}%), 미소장: {top_n - owned_cnt}권, 소장중 현재 대출가능 0권(품절): {zero_avail}권, 예약대기 존재: {has_holds}권")
    return df_cross


if __name__ == "__main__":
    t0 = time.time()
    df_20s = collect_data4library()
    collect_pnu_popular_books()
    collect_pnu_holdings_by_ddc()
    collect_unmet_demand_crossmatch(df_20s, top_n=300)
    print(f"\n🎉 전체 실제 데이터 수집 완료! (소요시간: {time.time() - t0:.1f}초)")
