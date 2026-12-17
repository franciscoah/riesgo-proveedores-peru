"""Punto 2: extrae del OCDS por año: ocid, tender_id, entidad, departamento, categoría, método, n participantes,
y la lista de participantes (tenderers) para cruzar con Listado de Ofertantes.
Uso: python3 scripts/14_ocds_tender_ids.py 2019 2020 ...  -> data/flat/tender_<AÑO>.csv.gz, tenderers_<AÑO>.csv.gz"""
import sys, gzip, json, csv, os
for y in sys.argv[1:]:
    out = f'data/flat/tender_{y}.csv.gz'
    if os.path.exists(out): print(y, 'ya existe'); continue
    n = 0
    with gzip.open(f'data/ocds/{y}.jsonl.gz', 'rt', encoding='utf-8') as fh, \
         gzip.open(out + '.tmp', 'wt', newline='', encoding='utf-8') as fo, \
         gzip.open(f'data/flat/tenderers_{y}.csv.gz', 'wt', newline='', encoding='utf-8') as ft:
        wo = csv.writer(fo); wt = csv.writer(ft)
        wo.writerow(['ocid', 'tender_id', 'buyer_id', 'departamento', 'provincia', 'category', 'method_details', 'n_tenderers', 'tender_date'])
        wt.writerow(['tender_id', 'tenderer_id'])
        for line in fh:
            d = json.loads(line); r = d.get('compiledRelease', d); t = r.get('tender') or {}
            b = (r.get('buyer') or {}).get('id', '')
            dep = prov = ''
            for p in r.get('parties') or []:
                if p.get('id') == b or 'buyer' in (p.get('roles') or []):
                    a = p.get('address') or {}; dep = a.get('department', ''); prov = a.get('region', ''); break
            tid = t.get('id', ''); ten = t.get('tenderers') or []
            wo.writerow([r.get('ocid'), tid, b, dep, prov, t.get('mainProcurementCategory', ''), t.get('procurementMethodDetails', ''),
                         len(ten), (t.get('tenderPeriod') or {}).get('startDate', '') or r.get('date', '')])
            for x in ten:
                wt.writerow([tid, (x.get('id') or '')])
            n += 1
    os.rename(out + '.tmp', out); print(y, n)
