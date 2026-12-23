"""Public data for the copy-trading test: SEC insider trades (Form 4 data sets) and CFTC positions of large traders. Usage: OUTDIR
Only officers' / directors' / 10 % owners' open-market buys (code P) are kept, plus SC 13D filing dates (activists) from the SEC form index."""
import csv
import gzip
import io
import os
import sys
import time
import zipfile

import requests

out = sys.argv[1]
UA = {"User-Agent": os.environ.get("SEC_UA") or "copy-trading research"}


def get(u):
    for k in range(4):
        try:
            r = requests.get(u, headers=UA, timeout=120)
            if r.status_code == 200:
                return r.content
            print(r.status_code, u, 'contact set' if os.environ.get('SEC_UA') else 'no contact set', flush=True)
            if r.status_code in (403, 404):
                return None
        except requests.RequestException as e:
            print(type(e).__name__, u, flush=True)
        time.sleep(3 * (k + 1))
    return None


def insiders():
    with gzip.open(f"{out}/insider_buys.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow("filed cik ticker owners role traded shares price".split())
        for y in range(2010, 2027):
            for q in range(1, 5):
                b = get(f"https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{y}q{q}_form345.zip")
                if not b:
                    continue
                z = zipfile.ZipFile(io.BytesIO(b))
                T = lambda n: csv.DictReader(io.TextIOWrapper(z.open(n), "utf-8", errors="replace"), delimiter="\t")
                sub = {r["ACCESSION_NUMBER"]: r for r in T("SUBMISSION.tsv") if r["DOCUMENT_TYPE"] == "4"}
                own = {}
                for r in T("REPORTINGOWNER.tsv"):
                    own.setdefault(r["ACCESSION_NUMBER"], []).append((r["RPTOWNERCIK"], r["RPTOWNER_RELATIONSHIP"], r.get("RPTOWNER_TITLE") or ""))
                n = 0
                for r in T("NONDERIV_TRANS.tsv"):
                    a = r["ACCESSION_NUMBER"]
                    if r["TRANS_CODE"] != "P" or a not in sub:
                        continue
                    s, o = sub[a], own.get(a, [("", "", "")])
                    w.writerow([s["FILING_DATE"], s["ISSUERCIK"], s["ISSUERTRADINGSYMBOL"], o[0][0], (o[0][1] + "|" + o[0][2])[:60],
                                r["TRANS_DATE"], r["TRANS_SHARES"], r["TRANS_PRICEPERSHARE"]])
                    n += 1
                print(y, q, len(sub), "filings", n, "buys", flush=True)
                time.sleep(.3)


def activists():
    with gzip.open(f"{out}/sc13d.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow("form name cik filed".split())
        for y in range(2010, 2027):
            for q in range(1, 5):
                b = get(f"https://www.sec.gov/Archives/edgar/full-index/{y}/QTR{q}/master.idx")
                n = 0
                for l in (b or b"").decode("latin1").splitlines():
                    p = l.split("|")
                    if len(p) == 5 and p[2] in ("SC 13D", "SCHEDULE 13D"):
                        w.writerow([p[2], p[1], p[0], p[3]])
                        n += 1
                print("13D", y, q, n, flush=True)
                time.sleep(.3)
    b = get("https://www.sec.gov/files/company_tickers.json")
    open(f"{out}/tickers.json", "wb").write(b or b"{}")


def cot():
    for y in range(2010, 2027):
        for k, n in (("fin", "fut_fin_txt"), ("dis", "fut_disagg_txt")):
            b = get(f"https://www.cftc.gov/files/dea/history/{n}_{y}.zip")
            if b:
                open(f"{out}/cot_{k}_{y}.zip", "wb").write(b)


PARTS = sys.argv[2].split(',') if len(sys.argv) > 2 else ['cot', 'insiders', 'activists']
for fn in [f for f in (cot, insiders, activists) if f.__name__ in PARTS]:
    try:
        fn()
    except Exception as e:  # noqa
        print(fn.__name__, "stopped:", repr(e)[:300], flush=True)
