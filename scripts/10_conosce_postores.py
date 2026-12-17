# Consolida CONOSCE_POSTOR<AÑO>_0.xlsx en data/conosce_extra/postores_<AÑO>.csv.gz
import openpyxl, sys, csv, gzip, os
for y in sys.argv[1:]:
    out=f'data/conosce_extra/postores_{y}.csv.gz'
    if os.path.exists(out): print(y,'ya existe'); continue
    wb=openpyxl.load_workbook(f'data/conosce_extra/CONOSCE_POSTOR{y}_0.xlsx',read_only=True)
    ws=wb.worksheets[0]; n=0
    with gzip.open(out+'.tmp','wt',newline='',encoding='utf-8') as fh:
        w=csv.writer(fh)
        for r in ws.iter_rows(values_only=True):
            w.writerow(['' if c is None else str(c).strip() for c in r]); n+=1
    os.rename(out+'.tmp',out); print(y,n,'filas')
