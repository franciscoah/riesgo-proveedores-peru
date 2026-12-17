"""Paso 1: scraping del histórico de sanciones del RNP (inhabilitaciones y multas).
Guarda CSV con fecha de corte en data/rnp/. Respetuoso: pageSize=1000, pausa de 2 s.
Uso: python scripts/01_scrape_rnp.py
"""
import re, time, sys, datetime as dt
from pathlib import Path
import requests
from bs4 import BeautifulSoup

BASE = "https://www.rnp.gob.pe/consultasenlinea/inhabilitados/"
OUT = Path(__file__).resolve().parent.parent / "data" / "rnp"
OUT.mkdir(parents=True, exist_ok=True)
STAMP = dt.date.today().isoformat()
PAGE = 1000

def fetch_all(endpoint, extra):
    rows, page = [], 1
    while True:
        params = dict(page=page, ruc="", razonSocial="", estVigencia=0, pageSize=PAGE, **extra)
        r = requests.get(BASE + endpoint, params=params, timeout=60)
        r.raise_for_status()
        html = r.content.decode("latin-1")
        soup = BeautifulSoup("<table>" + html + "</table>", "lxml")
        page_rows = []
        for tr in soup.find_all("tr"):
            if not tr.find("td", class_="numeral"):   # descarta fila de encabezado de grupo
                continue
            tds = tr.find_all("td", recursive=False)
            cells = [re.sub(r"\s+", " ", td.get_text(" ", strip=True).replace("\xa0", " ")).strip() for td in tds]
            page_rows.append(cells)                   # conserva también IDs que no son RUC (extranjeros)
        print(f"  {endpoint} page {page}: {len(page_rows)} filas", flush=True)
        rows += page_rows
        if len(page_rows) < PAGE:
            break
        page += 1
        time.sleep(2)
    return rows

import csv
def save(rows, name):
    width = max(len(r) for r in rows)
    path = OUT / f"{name}_{STAMP}.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([f"c{i}" for i in range(width)])
        for r in rows:
            w.writerow(r + [""] * (width - len(r)))
    print("guardado", path, len(rows), "filas")

print("Inhabilitaciones...")
inh = fetch_all("busqueda_carga_temp_def_vnv.asp", dict(tipoSancion=""))
save(inh, "inhabilitaciones")
time.sleep(2)
print("Multas...")
mul = fetch_all("busqueda_carga_multa_vnv.asp", {})
save(mul, "multas")
