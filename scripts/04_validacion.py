"""Paso 4: validación de viabilidad (P1, P2, P4, P7). Lee data/flat y data/rnp; escribe results/.
Uso: python -I scripts/04_validacion.py
"""
import glob, re, sys, io
from pathlib import Path
import pandas as pd, numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"; RES.mkdir(exist_ok=True)
buf = io.StringIO()
def P(*a):
    s = " ".join(str(x) for x in a); print(s); buf.write(s + "\n")
pd.set_option("display.width", 200, "display.max_columns", 30)

def rd(prefix):
    return pd.concat([pd.read_csv(f, dtype=str, low_memory=False) for f in sorted(glob.glob(str(ROOT/"data/flat"/f"{prefix}_*.csv.gz")))], ignore_index=True)

# ---------- OCDS: deduplicación por ocid (versión más reciente) ----------
pr = rd("procesos")
P("== P1. Perfil OCDS 2019-2026 ==")
P("filas totales (con duplicados entre archivos):", len(pr), "| ocid únicos:", pr.ocid.nunique())
pr["pub"] = pd.to_datetime(pr.publishedDate.str[:10], errors="coerce")
pr = pr.sort_values(["ocid", "pub"]).drop_duplicates("ocid", keep="last")
pr["start"] = pd.to_datetime(pr.tender_start.str[:10], errors="coerce")
pr["start"] = pr.start.fillna(pd.to_datetime(pr.date.str[:10], errors="coerce"))
pr["anio"] = pr.start.dt.year
for c in ["n_tenderers_field", "n_tenderers_list", "n_awards", "n_contracts", "tender_amount_pen"]:
    pr[c] = pd.to_numeric(pr[c], errors="coerce")
P("procesos únicos:", len(pr))
cov = pr.groupby("anio").agg(procesos=("ocid", "size"),
        pct_con_awards=("n_awards", lambda s: round(100*(s > 0).mean(), 1)),
        pct_con_contracts=("n_contracts", lambda s: round(100*(s > 0).mean(), 1)),
        pct_numTenderers=("n_tenderers_field", lambda s: round(100*s.notna().mean(), 1)),
        pct_lista_postores=("n_tenderers_list", lambda s: round(100*(s > 0).mean(), 1)),
        pct_monto_pen_pos=("tender_amount_pen", lambda s: round(100*(s > 0).mean(), 1)))
P(cov.loc[2018:2026].to_string())
P("\nMétodos más frecuentes (procesos únicos 2019+):")
P(pr[pr.anio >= 2019].method_details.value_counts().head(15).to_string())

# ---------- P2: numberOfTenderers vs lista de postores ----------
P("\n== P2. numberOfTenderers (campo) vs len(tender.tenderers) ==")
both = pr[pr.n_tenderers_field.notna() & pr.n_tenderers_list.notna() & (pr.anio >= 2019)]
P("procesos con ambos datos:", len(both), "| iguales:", f"{100*(both.n_tenderers_field == both.n_tenderers_list).mean():.1f}%",
  "| campo > lista:", f"{100*(both.n_tenderers_field > both.n_tenderers_list).mean():.1f}%",
  "| campo < lista:", f"{100*(both.n_tenderers_field < both.n_tenderers_list).mean():.1f}%")
nm = pr[pr.n_awards > 0]
P("Entre procesos adjudicados 2019+: postor único (campo==1) =", f"{100*(nm[nm.anio>=2019].n_tenderers_field==1).mean():.1f}%",
  "| lista==1 =", f"{100*(nm[nm.anio>=2019].n_tenderers_list==1).mean():.1f}%")
t = nm[nm.anio >= 2019].groupby("method_details").agg(n=("ocid","size"), campo1=("n_tenderers_field", lambda s: round(100*(s==1).mean(),1)),
        lista1=("n_tenderers_list", lambda s: round(100*(s==1).mean(),1)), campo_nulo=("n_tenderers_field", lambda s: round(100*s.isna().mean(),1)))
P(t.sort_values("n", ascending=False).head(10).to_string())

# ---------- Adjudicaciones ----------
aw = rd("adjudicaciones")
aw = aw.merge(pr[["ocid", "anio", "method_details"]], on="ocid", how="inner")   # solo versión vigente del proceso
# quitar posibles duplicados de la misma adjudicación en distintas versiones: ya filtrado por ocid único, pero un ocid vino de varios archivos
aw = aw.drop_duplicates(["ocid", "award_id", "supplier_id"])
def clase(s):
    if not isinstance(s, str): return "sin_id"
    if re.fullmatch(r"PE-RUC-\d{11}", s): return "RUC11"
    if re.fullmatch(r"PE-RUC-\d{7}", s): return "7dig(consorcio?)"
    if re.fullmatch(r"PE-RUC-L\d+", s): return "L+dig(extranjero?)"
    return "otro"
aw["clase"] = aw.supplier_id.map(clase)
P("\n== P4. Clases de ID de proveedor adjudicado (2019+) ==")
a19 = aw[aw.anio >= 2019]
P((a19.clase.value_counts()/len(a19)*100).round(2).to_string())
P("Ejemplos 7dig:", a19[a19.clase=="7dig(consorcio?)"].supplier_name.dropna().drop_duplicates().head(5).tolist())
P("Ejemplos L+dig:", a19[a19.clase=="L+dig(extranjero?)"].supplier_name.dropna().drop_duplicates().head(5).tolist())
P("Ejemplos otro:", a19[a19.clase=="otro"][["supplier_id","supplier_name"]].drop_duplicates().head(5).values.tolist())
P("% de nombres 'CONSORCIO' dentro de 7dig:", f"{100*a19[a19.clase=='7dig(consorcio?)'].supplier_name.str.contains('CONSORCIO', case=False, na=False).mean():.1f}%",
  "| dentro de RUC11:", f"{100*a19[a19.clase=='RUC11'].supplier_name.str.contains('CONSORCIO', case=False, na=False).mean():.2f}%")

# ---------- Contratos: fecha de referencia por adjudicación ----------
ct = rd("contratos")
ct = ct.drop_duplicates(["ocid", "contract_id"])
ct["fcon"] = pd.to_datetime(ct.date_signed.str[:10], errors="coerce")
cmin = ct.groupby(["ocid", "award_id"]).fcon.min().rename("fcon").reset_index()
aw = aw.merge(cmin, on=["ocid", "award_id"], how="left")
aw["fadj"] = pd.to_datetime(aw.award_date.str[:10], errors="coerce")
aw["fref"] = aw.fcon.fillna(aw.fadj)
aw["monto"] = pd.to_numeric(aw.amount, errors="coerce")
P("\nAdjudicaciones únicas (2019+):", len(aw[aw.anio>=2019]), "| con fecha de contrato:", f"{100*aw[aw.anio>=2019].fcon.notna().mean():.1f}%")

# ---------- Sanciones RNP ----------
inh = pd.read_csv(glob.glob(str(ROOT/"data/rnp/inhabilitaciones_*.csv"))[-1], dtype=str).fillna("")
mul = pd.read_csv(glob.glob(str(ROOT/"data/rnp/multas_*.csv"))[-1], dtype=str).fillna("")
s1 = pd.DataFrame({"ruc": inh.c3, "tipo": inh.c0, "inicio": pd.to_datetime(inh.c6, format="%d/%m/%Y", errors="coerce"),
                   "fin": pd.to_datetime(inh.c7, format="%d/%m/%Y", errors="coerce"), "infr": inh.c8})
s2 = pd.DataFrame({"ruc": mul.c3, "tipo": "Multa", "inicio": pd.to_datetime(mul.c5, format="%d/%m/%Y", errors="coerce"),
                   "fin": pd.NaT, "infr": mul.c7})
sa = pd.concat([s1, s2], ignore_index=True)
sa.to_csv(RES/"sanciones_normalizadas.csv", index=False)
P("\n== Sanciones normalizadas ==", len(sa), "| fechas nulas:", int(sa.inicio.isna().sum()))
first = sa.groupby("ruc").inicio.min().rename("primera_sancion")
firstinh = sa[sa.tipo != "Multa"].groupby("ruc").inicio.min().rename("primera_inhab")
a = aw[(aw.clase == "RUC11") & (aw.anio >= 2019)].copy()
a["ruc"] = a.supplier_id.str[-11:]
a = a.merge(first, left_on="ruc", right_index=True, how="left").merge(firstinh, left_on="ruc", right_index=True, how="left")
P("\n== P7. Relación temporal sanción–contrato (solo proveedores RUC de 11 dígitos, adjudicaciones 2019+) ==")
P("adjudicaciones RUC11:", len(a), "| proveedores únicos:", a.ruc.nunique())
sanc = a[a.primera_sancion.notna()]
P("proveedores que alguna vez fueron sancionados:", sanc.ruc.nunique(), f"({100*sanc.ruc.nunique()/a.ruc.nunique():.1f}% de los proveedores)")
sanc = sanc[sanc.fref.notna()]
antes = (sanc.fref < sanc.primera_sancion); desp = ~antes
P("adjudicaciones de sancionados:", len(sanc), "| ANTES de su primera sanción:", f"{100*antes.mean():.1f}%", "| en/después:", f"{100*desp.mean():.1f}%")
pv = sanc.groupby("ruc").agg(prim=("primera_sancion", "first"), antes=("fref", lambda s: 0), n=("fref", "size"))
pv["antes"] = sanc.assign(b=antes).groupby("ruc").b.sum(); pv["despues"] = pv.n - pv.antes
pv["anio_sancion"] = pv.prim.dt.year
P("proveedores con >=1 adjudicación ANTES de la sanción:", int((pv.antes > 0).sum()), f"({100*(pv.antes>0).mean():.1f}%)",
  "| con >=1 DESPUÉS:", int((pv.despues > 0).sum()), f"({100*(pv.despues>0).mean():.1f}%)",
  "| solo antes:", int(((pv.antes>0)&(pv.despues==0)).sum()), "| solo después:", int(((pv.antes==0)&(pv.despues>0)).sum()))
tab = pv.groupby("anio_sancion").agg(proveedores=("n", "size"), con_previo=("antes", lambda s: int((s>0).sum())),
        pct_previo=("antes", lambda s: round(100*(s>0).mean(), 1)), adj_antes=("antes", "sum"), adj_despues=("despues", "sum"))
P("\nPor año de primera sanción:"); P(tab.to_string())
# contratar estando inhabilitado
ih = sa[sa.tipo != "Multa"].copy()
ih["fin2"] = ih.fin.fillna(pd.Timestamp("2100-01-01"))
m = a[["ruc", "ocid", "award_id", "fref", "monto"]].merge(ih[["ruc", "inicio", "fin2"]], on="ruc")
m = m[(m.fref >= m.inicio) & (m.fref <= m.fin2)].drop_duplicates(["ocid", "award_id", "ruc"])
P("\nAdjudicaciones con fecha DENTRO de un periodo de inhabilitación (inicio–fin):", len(m), "| proveedores:", m.ruc.nunique())
# perspectiva predictiva: proveedores cuya 1ª adjudicación es anterior a la 1ª sanción
fa = a.groupby("ruc").fref.min().rename("primera_adj")
pp = pd.concat([fa, first], axis=1, join="inner")
P("\nProveedores con adjudicación y sanción:", len(pp), "| 1ª adjudicación antes de 1ª sanción:", int((pp.primera_adj < pp.primera_sancion).sum()),
  f"({100*(pp.primera_adj < pp.primera_sancion).mean():.1f}%)")
cohorte = a.groupby("ruc").agg(n_adj=("fref","size")).join(first, how="left")
cohorte["sancionado"] = cohorte.primera_sancion.notna()
P("Base de proveedores RUC11 2019+: total", len(cohorte), "| sancionados alguna vez", int(cohorte.sancionado.sum()), f"({100*cohorte.sancionado.mean():.1f}%)")
pv.reset_index().to_csv(RES/"p7_por_proveedor.csv", index=False)
tab.to_csv(RES/"p7_por_anio_sancion.csv")
cov.to_csv(RES/"p1_cobertura_por_anio.csv")
(RES/"reporte_paso4.txt").write_text(buf.getvalue(), encoding="utf-8")
