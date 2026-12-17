"""Paso 7: consolida CONOSCE (consorcios con integrantes y miembros de comité) y mide cobertura frente al OCDS y a las sanciones."""
import pandas as pd, glob, re, sys
MODE = sys.argv[1] if len(sys.argv) > 1 else "cons"   # cons | comite
D = "data/conosce/"
def rd(f):
    d = pd.read_excel(f, dtype=str); d.columns = [c.lower() for c in d.columns]; return d
if MODE == "cons":
    cs = pd.concat([rd(f) for f in sorted(glob.glob(D+"CONOSCE_CONSORCIO*.xlsx"))], ignore_index=True)
    cs.columns = ["anio","cod","consorcio","ruc_m","miembro"]
    cs.to_csv("data/conosce_consorcios.csv.gz", index=False)
    print("CONSORCIOS: filas", len(cs), "| códigos únicos", cs.cod.nunique(), "| RUC miembros únicos", cs.ruc_m.nunique())
    print("RUC miembro de 11 dígitos: %.1f%%" % (100*cs.ruc_m.str.fullmatch(r"\d{11}").mean()))
    print(cs.groupby("anio").agg(filas=("cod","size"), consorcios=("cod","nunique")).to_string())
    a = pd.concat([pd.read_csv(f, dtype=str, usecols=["ocid","award_id","supplier_id","award_date"]) for f in sorted(glob.glob("data/flat/adjudicaciones_*.csv.gz"))]).drop_duplicates()
    a = a[a.supplier_id.str.fullmatch(r"PE-RUC-\d{5,7}", na=False)].copy(); a["cod"] = a.supplier_id.str[7:]; a["anio"] = a.award_date.str[:4]
    m = a.cod.isin(set(cs.cod))
    print("\nCOBERTURA OCDS: adjudicaciones de consorcio con código en CONOSCE: %d de %d (%.1f%%)" % (m.sum(), len(a), 100*m.mean()))
    print(a.assign(m=m).groupby("anio").m.agg(["size","mean"]).round(3).loc["2019":"2026"].to_string())
    san = pd.read_csv("results/sanciones_normalizadas.csv", dtype={"ruc": str}); ss = set(san.ruc)
    cm = cs[cs.ruc_m.isin(ss)]
    print("\nIntegrantes alguna vez sancionados: %d RUC (en %d consorcios distintos)" % (cm.ruc_m.nunique(), cm.cod.nunique()))
if MODE == "comite":
    rows = []
    for f in sorted(glob.glob(D+"CONOSCE_MIEMBROCOMITE*.xlsx")):
        y = re.search(r"(\d{4})_0", f).group(1); d = rd(f); d.columns = ["cod_conv","miembro"]; d["anio"] = y
        rows.append(d)
        print("COMITÉ", y, "| filas", len(d), "| convocatorias", d.cod_conv.nunique(), "| personas distintas", d.miembro.nunique(), "| %% ofuscado %.1f" % (100*d.miembro.str.contains("OFUSCADO", case=False, na=False).mean()))
    pd.concat(rows).to_csv("data/conosce_comite.csv.gz", index=False)
