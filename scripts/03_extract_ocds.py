"""Paso 3: aplana los JSONL.gz del OCDS a tablas CSV.gz (procesos, adjudicaciones, contratos).
Sin deduplicar: eso se hace en el paso 4 (por ocid, quedándose con la versión más reciente).
Uso: python -I scripts/03_extract_ocds.py [año ...]   (por defecto: todos los .jsonl.gz presentes)
"""
import gzip, json, csv, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC, OUT = ROOT / "data" / "ocds", ROOT / "data" / "flat"
OUT.mkdir(parents=True, exist_ok=True)

def g(d, *ks):
    for k in ks:
        if not isinstance(d, dict): return None
        d = d.get(k)
    return d

def extract(year):
    fin = SRC / f"{year}.jsonl.gz"
    paths = {n: OUT / f"{n}_{year}.csv.gz" for n in ("procesos", "adjudicaciones", "contratos")}
    fh = {n: gzip.open(p, "wt", newline="", encoding="utf-8") for n, p in paths.items()}
    W = {n: csv.writer(f) for n, f in fh.items()}
    W["procesos"].writerow("file_year ocid date publishedDate buyer_id buyer_name method method_details category tender_start tender_end n_tenderers_field n_tenderers_list tender_amount tender_currency tender_amount_pen n_awards n_contracts".split())
    W["adjudicaciones"].writerow("file_year ocid award_id award_date supplier_id supplier_name amount currency n_suppliers".split())
    W["contratos"].writerow("file_year ocid contract_id award_id date_signed period_start period_end amount currency status has_completion".split())
    n = 0
    with gzip.open(fin, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line); n += 1
            t = d.get("tender") or {}
            aw, ct = d.get("awards") or [], d.get("contracts") or []
            ten = t.get("tenderers")
            W["procesos"].writerow([year, d.get("ocid"), d.get("date"), d.get("publishedDate"), g(d,"buyer","id"), g(d,"buyer","name"),
                t.get("procurementMethod"), t.get("procurementMethodDetails"), t.get("mainProcurementCategory"),
                g(t,"tenderPeriod","startDate"), g(t,"tenderPeriod","endDate"), t.get("numberOfTenderers"),
                len(ten) if isinstance(ten, list) else None,
                g(t,"value","amount"), g(t,"value","currency"), g(t,"value","amount_PEN"), len(aw), len(ct)])
            for a in aw:
                sup = a.get("suppliers") or [{}]
                for s in sup:
                    W["adjudicaciones"].writerow([year, d.get("ocid"), a.get("id"), a.get("date"), s.get("id"), s.get("name"),
                        g(a,"value","amount"), g(a,"value","currency"), len(a.get("suppliers") or [])])
            for c in ct:
                W["contratos"].writerow([year, d.get("ocid"), c.get("id"), c.get("awardID"), c.get("dateSigned"),
                    g(c,"period","startDate"), g(c,"period","endDate"), g(c,"value","amount"), g(c,"value","currency"),
                    c.get("status"), c.get("contractCompletion") is not None])
    for f in fh.values(): f.close()
    print(f"{year}: {n} registros", flush=True)

if __name__ == "__main__":
    years = sys.argv[1:] or sorted(p.name[:4] for p in SRC.glob("*.jsonl.gz"))
    for y in years: extract(y)
