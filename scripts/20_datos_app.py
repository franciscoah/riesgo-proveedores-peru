"""Paso 3 (parte app): tablas de detalle para la ficha del proveedor. Sin RUC ni nombres de proveedores.
Uso: python3 scripts/20_datos_app.py <CORTE>   (después de 19 ... salida <CORTE>)
  adjudicaciones.parquet  una fila por adjudicación: id, año, entidad, rubro, departamento, monto
  ofertas.parquet         una fila por oferta: proceso (código interno), id, año  -> la app arma la red con esto
  sancionados.parquet     ids ya sancionados a la fecha de corte
y agrega a proveedores.parquet el departamento y el rubro principales."""
import sys, glob, hashlib, importlib.util as u
from pathlib import Path
import numpy as np, pandas as pd
s = u.spec_from_file_location("r17", Path(__file__).with_name("17_robustez_cortes.py")); R = u.module_from_spec(s); s.loader.exec_module(R)
c = sys.argv[1]; cut = pd.Timestamp(c); vista = {"2024-09-30": "retrospectiva", "2026-09-30": "actual"}[c]; out = Path("data/app")/vista
SAL = __import__("os").environ["CLAVE_CODIGOS"]  # clave privada, no se publica; h = lambda r: hashlib.sha256((SAL + r).encode()).hexdigest()[:10]
RUB = {"goods": "Bienes", "services": "Servicios", "works": "Obras"}
ent = pd.concat([pd.read_csv(f, dtype=str, usecols=["buyer_id","buyer_name"]) for f in sorted(glob.glob("data/flat/procesos_*.csv.gz"))]).drop_duplicates("buyer_id", keep="last").set_index("buyer_id").buyer_name.str.split().str.join(" ")
a = pd.read_pickle(R.CA/"adj.pkl"); a = a[a.fecha <= cut]; T = pd.read_parquet(out/"proveedores.parquet")
cod, rucs = pd.factorize(a.ruc); ids = pd.Index([h(r) for r in rucs]); en = ids.isin(T.id)
A = pd.DataFrame({"id": pd.Categorical.from_codes(cod, ids), "anio": a.fecha.dt.year.values.astype("int16"), "entidad": pd.Categorical(a.buyer_id.astype(str).map(ent).values),
                  "rubro": pd.Categorical(a["cat"].astype(str).map(RUB).fillna("Sin dato").values), "departamento": pd.Categorical(a.dep.astype(str).str.title().replace("Nan", "Sin dato").values), "monto": a.monto.values.astype("float64"), "consorcio": a.cons.values.astype("int8")})
A = A[en[cod]].sort_values("id"); A["id"] = A.id.astype(str); A.to_parquet(out/"adjudicaciones.parquet", index=False)
def principal(col):
    g = A.groupby(["id", col], observed=True).size().rename("n").reset_index().sort_values(["n", col], ascending=[False, True]).drop_duplicates("id"); return g.set_index("id")[col].astype(str)
for col in ("departamento", "rubro"): T[col] = T.id.map(principal(col))
if vista == "retrospectiva":      # ranking del criterio de solo volumen (modelo A), para comparar en la pantalla de desempeño
    Z = pd.read_pickle(R.CA/f"scores_{c}.pkl"); m = np.zeros(len(Z["idx"]))
    for p in range(R.N_PART):
        g = R.grupo(Z["idx"], p); x = np.zeros(len(m))
        for l in (0, 1): x[g != l] = Z["s"][(p, "A", l)]
        m += pd.Series(x).rank(pct=True).values
    T["posicion_volumen"] = T.id.map(pd.Series(pd.Series(-m).rank(method="first").values.astype(int), index=[h(r) for r in Z["idx"]]))
    pd.read_csv("results/robustez_metricas.csv").query("modelo in ['A','D']").to_parquet("data/app/cortes.parquet", index=False)
T.to_parquet(out/"proveedores.parquet", index=False)
o = pd.read_pickle(R.CA/"of.pkl"); o = o[o.f <= cut]; oc = o.ruc.cat.codes.values; cats = o.ruc.cat.categories; usados = np.unique(oc); hh = np.empty(len(cats), object); hh[usados] = [h(str(cats[i])) for i in usados]
O = pd.DataFrame({"proceso": pd.factorize(o.lic.cat.codes.values)[0].astype("int32"), "id": hh[oc], "anio": o.f.dt.year.values.astype("int16")}).sort_values("proceso"); O.to_parquet(out/"ofertas.parquet", index=False)
f = R.sanciones(); S = pd.DataFrame({"id": [h(r) for r in f[f <= cut].index]}); S.to_parquet(out/"sancionados.parquet", index=False)
# control: los conteos deben coincidir con las variables del modelo
n1 = A.groupby("id").size().reindex(T.id).values; n2 = O.groupby("id").size().reindex(T.id).fillna(0).values
print(vista, "adjudicaciones", A.shape, "ofertas", O.shape, "| cuadra con n_adj:", (n1 == T.n_adj.values).all(), "| con vol_of:", (n2 == T.vol_of.values).all(), "| sin entidad:", A.entidad.isna().sum(), "| nulos dep/rubro:", T[["departamento","rubro"]].isna().sum().sum())
