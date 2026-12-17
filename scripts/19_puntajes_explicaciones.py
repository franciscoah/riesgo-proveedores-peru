"""Paso 2 del prototipo: puntaje, nivel de riesgo y motivos por proveedor (salida para la app).

Uso: python3 scripts/19_puntajes_explicaciones.py modelo <CORTE> [seg]   # reanudable
     python3 scripts/19_puntajes_explicaciones.py salida <CORTE>         # -> data/app/<vista>/*.parquet
Vistas: 2024-09-30 = retrospectiva (ya se conoce el resultado) | 2026-09-30 = actual.
Cada proveedor lo puntúan 5 modelos D que nunca lo vieron en entrenamiento (mismo esquema validado en 17).
"""
import sys, time, hashlib, importlib.util as u
from pathlib import Path
import numpy as np, pandas as pd
s = u.spec_from_file_location("r17", Path(__file__).with_name("17_robustez_cortes.py")); R = u.module_from_spec(s); s.loader.exec_module(R)
VISTA = {"2024-09-30": ("retrospectiva", "2022-09-30"), "2026-09-30": ("actual", "2024-09-30")}
COLS = R.SPECS["D"]; SAL = __import__("os").environ["CLAVE_CODIGOS"]  # clave privada, no se publica
NIVELES = [(0.01, "Muy alto"), (0.10, "Alto"), (0.30, "Medio"), (1.01, "Bajo")]      # por posición en el ranking

# concepto -> variables que lo forman (los SHAP se suman dentro del concepto)
GRUPOS = {
    "Cantidad de adjudicaciones": ["n_adj"], "Montos adjudicados": ["lm_sum","lm_max","lm_mean"],
    "Antigüedad como proveedor": ["antig_dias","n_anios"], "Actividad reciente": ["recencia_dias"],
    "Tipo de competencia": ["share_comp","share_single","nt_comp"], "Rubro": ["share_obras","share_bienes"],
    "Participación en consorcios": ["share_cons"], "Entidades con las que contrata": ["n_ent","top_ent_share"],
    "Historial de sus entidades": ["tasa_ent_mean","tasa_ent_max"], 
    # vol_of y la exposición a sancionados van juntos: están muy correlacionados y en 17/18 la exposición casi no aporta por sí
    # sola. Separarla haría que SHAP le reparta crédito del volumen y que se señale a un proveedor por sus competidores.
    "Actividad de licitación": ["vol_of","sanc_lic","sanc_dist","sanc_share"]}
assert sorted(sum(GRUPOS.values(), [])) == sorted(COLS)

ent = lambda v: f"{v:,.0f}".replace(",", ".")
def soles(l):
    v = 10**l; return f"S/ {v/1e6:.1f} millones".replace(".", ",") if v >= 1e6 else f"S/ {ent(v)}"
pc = lambda v: f"{100*v:.0f} %"
def tiempo(d): return f"{d/365.25:.1f} años".replace(".", ",") if d >= 365 else f"{ent(d)} días"
pl = lambda n, a, b: f"{ent(n)} {a if round(n) == 1 else b}"
FRASE = {   # hechos verificables del proveedor; no afirman causa ni culpa
    "n_adj": lambda v: f"Ganó {pl(v,'adjudicación','adjudicaciones')}", "lm_sum": lambda v: f"Monto total adjudicado: {soles(v)}",
    "lm_max": lambda v: f"Mayor adjudicación: {soles(v)}", "lm_mean": lambda v: f"Adjudicación típica (media geométrica): {soles(v)}",
    "antig_dias": lambda v: f"Primera adjudicación registrada hace {tiempo(v)}", "n_anios": lambda v: f"Con adjudicaciones en {pl(v,'año distinto','años distintos')}",
    "recencia_dias": lambda v: f"Última adjudicación hace {tiempo(v)}", "share_comp": lambda v: f"{pc(v)} de sus adjudicaciones fue por procedimiento competitivo",
    "share_single": lambda v: f"{pc(v)} de sus procesos competitivos tuvo un solo participante registrado", "nt_comp": lambda v: f"Promedio de {ent(v)} participantes registrados en los procesos que ganó",
    "share_obras": lambda v: f"{pc(v)} de sus adjudicaciones son obras", "share_bienes": lambda v: f"{pc(v)} de sus adjudicaciones son bienes",
    "share_cons": lambda v: f"{pc(v)} de sus adjudicaciones fue en consorcio", "n_ent": lambda v: f"Contrata con {pl(v,'entidad','entidades')}",
    "top_ent_share": lambda v: f"{pc(v)} de sus adjudicaciones viene de una sola entidad",
    "tasa_ent_mean": lambda v: f"En sus entidades, en promedio {100*v:.1f} % de los proveedores ya tenía sanción".replace(".", ","),
    "tasa_ent_max": lambda v: f"En una de sus entidades, {100*v:.1f} % de los proveedores ya tenía sanción".replace(".", ","),
    "vol_of": lambda v: f"Presentó {pl(v,'oferta','ofertas')}, ganadas o no", "sanc_lic": lambda v: f"Compitió con algún sancionado en {pl(v,'proceso','procesos')}",
    "sanc_dist": lambda v: f"Compitió con {pl(v,'empresa sancionada distinta','empresas sancionadas distintas')}", "sanc_share": lambda v: f"En {pc(v)} de sus ofertas competía algún sancionado"}
ETQ_NULO = "Sin dato"

def modelo(c, lim=160):
    import shap; from sklearn.ensemble import HistGradientBoostingClassifier
    t0 = time.time(); vista, ctr = VISTA[c]; first = R.sanciones()
    Tr, Te = pd.read_pickle(R.CA/f"feats_{ctr}.pkl"), pd.read_pickle(R.CA/f"feats_{c}.pkl"); ytr = R.etiqueta(Tr.index, first, pd.Timestamp(ctr), pd.Timestamp(ctr) + pd.DateOffset(years=2))
    d = R.CA/f"shap_{c}"; d.mkdir(exist_ok=True); falta = 0
    for p in range(R.N_PART):
        gtr, gte = R.grupo(Tr.index, p), R.grupo(Te.index, p)
        for l in (0, 1):
            f = d/f"{p}_{l}.npz"
            if f.exists(): continue
            if time.time() - t0 > lim: falta += 1; continue
            m = HistGradientBoostingClassifier(**R.HGB).fit(Tr[COLS][gtr == l].values, ytr[gtr == l]); X = Te[COLS][gte != l].values
            ex = shap.TreeExplainer(m); sv = ex.shap_values(X); base = float(np.ravel(ex.expected_value)[0]); err = np.abs(sv.sum(1) + base - m.decision_function(X)).max()
            np.savez(f, i=np.where(gte != l)[0], sv=sv.astype(np.float32), base=base, p=m.predict_proba(X)[:, 1]); print(p, l, f"error de suma SHAP={err:.1e} {time.time()-t0:.0f}s", flush=True)
    print(c, "faltan", falta)

def salida(c):
    vista, ctr = VISTA[c]; Te = pd.read_pickle(R.CA/f"feats_{c}.pkl"); n = len(Te); gn = list(GRUPOS); X = Te[COLS]
    sv = np.zeros((R.N_PART, n, len(COLS)), np.float32); P = np.zeros((R.N_PART, n))
    for p in range(R.N_PART):
        for l in (0, 1): z = np.load(R.CA/f"shap_{c}"/f"{p}_{l}.npz"); sv[p, z["i"]] = z["sv"]; P[p, z["i"]] = z["p"]
    # rango percentil medio: los 10 modelos no comparten escala de probabilidad
    punt = np.mean([pd.Series(x).rank(pct=True).values for x in P], 0); o = np.argsort(-punt, kind="stable"); pos = np.empty(n, int); pos[o] = np.arange(1, n+1)
    fr = pos/n; niv = np.select([fr <= k for k, _ in NIVELES], [v for _, v in NIVELES], "Bajo")
    ids = np.array([hashlib.sha256((SAL + r).encode()).hexdigest()[:10] for r in Te.index]); assert len(set(ids)) == n
    G = np.stack([sv[:, :, [COLS.index(v) for v in GRUPOS[g]]].sum(2) for g in gn], 2)       # modelo x proveedor x concepto
    gm = G.mean(0); acuerdo = (np.sign(G) == np.sign(gm)[None]).mean(0); svm = sv.mean(0)
    pct = X.rank(pct=True, method="average").values
    T = X[[v for v in COLS]].reset_index(drop=True); T.insert(0, "id", ids); T.insert(1, "posicion", pos); T.insert(2, "nivel", niv); T.insert(3, "percentil", np.round(100*(1-(pos-1)/n), 2))
    if vista == "retrospectiva": T["sancionado_despues"] = R.etiqueta(Te.index, R.sanciones(), pd.Timestamp(c), pd.Timestamp(c)+pd.DateOffset(years=2))
    E = []
    for j, g in enumerate(gn):                     # la frase usa la variable de mayor peso dentro del concepto
        k = np.array([COLS.index(v) for v in GRUPOS[g]]); w = k[np.abs(svm[:, k]).argmax(1)]; val = X.values[np.arange(n), w]; q = pct[np.arange(n), w]
        fr_ = [FRASE[COLS[a]](b) if b == b else ETQ_NULO for a, b in zip(w, val)]
        if g == "Actividad de licitación":
            w = np.full(n, COLS.index("vol_of")); val = X.vol_of.values; q = pct[:, w[0]]
            fr_ = [f"Presentó {pl(a,'oferta','ofertas')}, ganadas o no; en {ent(b)} competía algún proveedor ya sancionado" if a > 0 else "Sin ofertas registradas en el Listado de Ofertantes" for a, b in zip(val, X.sanc_lic)]
        E.append(pd.DataFrame({"id": ids, "concepto": g, "contribucion": gm[:, j], "acuerdo": acuerdo[:, j], "variable": [COLS[a] for a in w], "valor": val, "percentil_valor": q, "hecho": fr_}))
    E = pd.concat(E, ignore_index=True); E["orden"] = E.contribucion.abs().groupby(E.id).rank(ascending=False, method="first").astype(int)
    out = Path("data/app")/vista; out.mkdir(parents=True, exist_ok=True)
    T.sort_values("posicion").to_parquet(out/"proveedores.parquet", index=False); E.sort_values(["id", "orden"]).to_parquet(out/"explicaciones.parquet", index=False)
    priv = Path("data/privado"); priv.mkdir(exist_ok=True); pd.DataFrame({"id": ids, "ruc": Te.index}).to_parquet(priv/f"equivalencia_{vista}.parquet", index=False)   # NO la lee la app
    # --- estabilidad de los motivos en los 5 modelos, proveedores Alto/Muy alto ---
    t = np.where(fr <= .10)[0]; top = lambda M: np.argsort(-M, 1)[:, :3]; ref = top(gm[t]); ov = np.mean([[len(set(a) & set(b))/3 for a, b in zip(ref, top(G[p][t]))] for p in range(R.N_PART)])
    r1 = np.mean([(top(G[p][t])[:, 0] == ref[:, 0]).mean() for p in range(R.N_PART)]); prin = np.take_along_axis(acuerdo[t], ref, 1)
    print(f"{vista}: {n} proveedores | coincidencia top-3 motivos {100*ov:.0f}% | mismo motivo n.1 {100*r1:.0f}% | top-3 con dirección igual en 5/5 modelos {100*(prin == 1).mean():.0f}% | correlación de ranking entre modelos {pd.DataFrame(P.T).corr('spearman').values[np.triu_indices(5,1)].mean():.3f}")
    print(T.nivel.value_counts().to_string())
    if "sancionado_despues" in T: print(T.groupby("nivel").sancionado_despues.agg(["sum","mean"]).round(4).to_string())
    print("peso medio |SHAP|:", pd.Series(np.abs(gm).mean(0), gn).sort_values(ascending=False).round(3).to_dict())
    for pos_ in (1, 25, n//20, n//2):
        i = T.id[T.posicion == pos_].iloc[0]; e = E[E.id == i].sort_values("orden").head(4); print(f"\n#{pos_} {i} {T.nivel[T.id == i].iloc[0]}"); print(e[["concepto","contribucion","acuerdo","hecho","percentil_valor"]].round(2).to_string(index=False))

{"modelo": modelo, "salida": salida}[sys.argv[1]](sys.argv[2], *[int(x) for x in sys.argv[3:]])
