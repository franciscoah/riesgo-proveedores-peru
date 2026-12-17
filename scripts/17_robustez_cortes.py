"""Paso 1 del prototipo: robustez del MVP en varios cortes, con control de mercado y placebo (cierra P14).

Uso (por etapas, cada una con caché en data/cache/robustez/):
  python3 scripts/17_robustez_cortes.py base               # adjudicaciones y ofertas con su mercado
  python3 scripts/17_robustez_cortes.py feats <CORTE>      # variables al corte (+ placebos)
  python3 scripts/17_robustez_cortes.py train <CORTE_TEST> [n_seg]  # entrena; reanudable, para a los n_seg segundos
  python3 scripts/17_robustez_cortes.py boot <CORTE_TEST>  # métricas y bootstrap pareado
  python3 scripts/17_robustez_cortes.py report             # tablas en results/robustez_*.csv

Especificaciones: A, B, C y D son las del notebook MVP (misma lógica).
  E = C + mercado (categoría x departamento) + actividad de licitación (sin mirar sancionados)
  F = E + exposición a sancionados por co-licitación         -> F - E = aporte propio de la red
  P = E + misma exposición con "sancionados" placebo (mismo decil de volumen y mercado principal)
"""
import os, sys, glob, time, zlib, hashlib, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent; os.chdir(ROOT)
CA = ROOT / "data" / "cache" / "robustez"; CA.mkdir(parents=True, exist_ok=True)

# corte de prueba -> corte de entrenamiento. La ventana de etiqueta es de 2 años y la de
# entrenamiento termina justo en el corte de prueba (sin solape).
PARES = {"2021-12-31": "2019-12-31", "2022-12-31": "2020-12-31", "2023-12-31": "2021-12-31", "2024-09-30": "2022-09-30"}
CORTES = sorted(set(PARES) | set(PARES.values()))
N_PART, N_PLAC, B = 5, 4, 500
HGB = dict(max_iter=250, learning_rate=0.04, max_depth=4, min_samples_leaf=40, l2_regularization=1.0, random_state=0)

VOL = ["n_adj","lm_sum","antig_dias"]
FLAGS = VOL + ["lm_max","lm_mean","recencia_dias","n_anios","share_comp","share_single","nt_comp","share_obras","share_bienes","share_cons"]
FULL = FLAGS + ["n_ent","tasa_ent_mean","tasa_ent_max","top_ent_share"]
EXPO = ["sanc_lic","sanc_dist","sanc_share"]
COLIC = ["vol_of"] + EXPO
MKT = ["m_dens_adj","m_dens_adj_max","m_n_mkt","m_n_dep","m_dep","m_cat","o_dens","o_n_mkt","o_n_dep","o_sh_works","o_sh_goods"]
LICIT = ["vol_of","bid_med","compet_tot","o_antig","o_recencia"]
E_ = FULL + MKT + LICIT
SPECS = {"A": VOL, "B": FLAGS, "C": FULL, "D": FULL + COLIC, "E": E_, "F": E_ + EXPO}

def sanciones():
    sa = pd.read_csv("results/sanciones_normalizadas.csv", dtype={"ruc": str}, parse_dates=["inicio"]).dropna(subset=["inicio"])
    return sa.groupby("ruc").inicio.min()

def base():
    T = pd.concat([pd.read_csv(f, dtype=str, usecols=["ocid","tender_id","departamento","category"]) for f in sorted(glob.glob("data/flat/tender_20*.csv.gz"))])
    T["dep"] = T.departamento.fillna("NA").str.upper().str.strip(); T["cat"] = T.category.fillna("NA")
    # --- adjudicaciones: misma lógica del notebook (celda 1.1) + departamento y categoría ---
    pr = pd.concat([pd.read_csv(f, dtype=str, usecols=["ocid","buyer_id","method_details","category","n_tenderers_field"])
                    for f in sorted(glob.glob("data/flat/procesos_*.csv.gz"))]).drop_duplicates("ocid")
    aw = pd.concat([pd.read_csv(f, dtype=str, usecols=["ocid","award_id","award_date","supplier_id","amount","currency"])
                    for f in sorted(glob.glob("data/flat/adjudicaciones_*.csv.gz"))])
    aw = aw.drop_duplicates(["ocid","award_id","supplier_id"]).merge(pr, on="ocid", how="inner")
    aw["fecha"] = pd.to_datetime(aw.award_date.str[:10], errors="coerce"); aw = aw[aw.fecha.notna()]
    aw = aw.merge(T[["ocid","dep"]].drop_duplicates("ocid"), on="ocid", how="left"); aw["dep"] = aw.dep.fillna("NA")
    cs = pd.read_csv("data/conosce_consorcios.csv.gz", dtype=str)[["cod","ruc_m"]].drop_duplicates()
    r11 = aw[aw.supplier_id.str.fullmatch(r"PE-RUC-\d{11}", na=False)].copy(); r11["ruc"] = r11.supplier_id.str[-11:]; r11["cons"] = 0
    rc = aw[aw.supplier_id.str.fullmatch(r"PE-RUC-\d{5,7}", na=False)].copy(); rc["cod"] = rc.supplier_id.str[7:]
    rc = rc.merge(cs, on="cod", how="inner").rename(columns={"ruc_m": "ruc"}); rc["cons"] = 1
    A = pd.concat([r11, rc], ignore_index=True); del aw, r11, rc, pr
    NOCOMP = {"Contratación Directa","Regímen Especial","Convenio","Contratación Internacional","Procedimiento Especial de Contratación"}
    A["comp"] = (~A.method_details.isin(NOCOMP)).astype(float); A["nt"] = pd.to_numeric(A.n_tenderers_field, errors="coerce")
    A["single"] = np.where((A.comp == 1) & A.nt.notna(), (A.nt == 1).astype(float), np.nan); A["nt_comp"] = A.nt.where(A.comp == 1)
    A["monto"] = pd.to_numeric(A.amount, errors="coerce").where(A.currency == "PEN"); A["lm"] = np.log10(A.monto.where(A.monto > 0))
    A["obras"] = (A.category == "works").astype(float); A["bienes"] = (A.category == "goods").astype(float)
    A["cat"] = A.category.fillna("NA"); A["mkt"] = (A.cat + "|" + A.dep)
    for c in ["buyer_id","cat","dep","mkt"]: A[c] = A[c].astype("category")
    A = A[["ruc","fecha","buyer_id","comp","single","nt_comp","lm","monto","obras","bienes","cons","cat","dep","mkt"]]
    A.to_pickle(CA / "adj.pkl"); print("adjudicaciones", A.shape, "| sin departamento: %.1f%%" % (100*(A.dep == "NA").mean()))
    del A
    # --- ofertas con mercado (enlace codigo_convocatoria = tender.id) ---
    o = pd.read_pickle("data/conosce_extra/ofertas.pkl")
    T = T.drop_duplicates("tender_id").set_index("tender_id")
    cats = o.lic.cat.categories.astype(str); conv = pd.Index(cats.str.rsplit("-", n=1).str[0])
    m = T.reindex(conv); cod = o.lic.cat.codes.values
    cat_l = m.cat.fillna("NA").values; dep_l = m.dep.fillna("NA").values
    o["cat"] = pd.Categorical(cat_l[cod]); o["dep"] = pd.Categorical(dep_l[cod]); o["mkt"] = pd.Categorical((pd.Series(cat_l) + "|" + pd.Series(dep_l)).values[cod])
    o["nb"] = np.bincount(cod)[cod].astype(np.int32)
    o.to_pickle(CA / "of.pkl"); print("ofertas", o.shape, "| sin mercado: %.1f%%" % (100*(o.dep == "NA").mean()))

def vars_abc(A, first, cut):
    """Variables A-C: idénticas a snapshot() del notebook."""
    a0 = A[A.fecha <= cut]; f_all = first.reindex(a0.ruc.unique()); elig = f_all[~(f_all <= cut)].index
    a = a0[a0.ruc.isin(elig)]; g = a.groupby("ruc")
    F = pd.DataFrame({
        "n_adj": g.size(), "lm_sum": np.log10(g.monto.sum(min_count=1).where(lambda s: s > 0)), "lm_max": g.lm.max(), "lm_mean": g.lm.mean(),
        "antig_dias": (cut - g.fecha.min()).dt.days, "recencia_dias": (cut - g.fecha.max()).dt.days,
        "n_anios": a.assign(an=a.fecha.dt.year).groupby("ruc").an.nunique(),
        "share_comp": g.comp.mean(), "share_single": g.single.mean(), "nt_comp": g.nt_comp.mean(),
        "share_obras": g.obras.mean(), "share_bienes": g.bienes.mean(), "share_cons": g.cons.mean()})
    sanc = set(first[first <= cut].index)
    allp = a0[["buyer_id","ruc"]].drop_duplicates()
    rate = allp.assign(s=allp.ruc.isin(sanc)).groupby("buyer_id", observed=True).s.mean()
    p = allp[allp.ruc.isin(elig)].copy(); p["t"] = p.buyer_id.map(rate).astype(float); gp = p.groupby("ruc")
    F["n_ent"] = gp.size(); F["tasa_ent_mean"] = gp.t.mean(); F["tasa_ent_max"] = gp.t.max()
    F["top_ent_share"] = a.groupby(["ruc","buyer_id"], observed=True).size().groupby("ruc").agg("max") / F.n_adj
    # mercado según adjudicaciones: % de proveedores ya sancionados en cada categoría x departamento
    mp = a0[["mkt","ruc"]].drop_duplicates(); dm = mp.assign(s=mp.ruc.isin(sanc)).groupby("mkt", observed=True).s.mean()
    dd = a.mkt.map(dm).astype(float).groupby(a.ruc); F["m_dens_adj"] = dd.mean(); F["m_dens_adj_max"] = dd.max()
    F["m_n_mkt"] = a.groupby("ruc").mkt.nunique(); F["m_n_dep"] = a.groupby("ruc").dep.nunique()
    for c in ["dep","cat"]:
        v = a.groupby(["ruc", c], observed=True).size().rename("n").reset_index().sort_values(["n", c], ascending=[False, True]).drop_duplicates("ruc")
        F["m_" + c] = pd.Series(v[c].cat.codes.values.astype(float), index=v.ruc.values)
    return F

def expos(e, marc):
    """Exposición por co-licitación a un conjunto de empresas (misma lógica que colicitacion() del notebook)."""
    e = e[["lic","ruc"]].copy(); e["m"] = e.ruc.isin(marc).astype(np.int32)
    e["otros"] = e.groupby("lic", observed=True).m.transform("sum") - e.m
    g = e.groupby("ruc", observed=True); out = pd.DataFrame({"vol_of": g.lic.nunique(), "sanc_lic": (e.otros > 0).groupby(e.ruc, observed=True).sum()})
    mk = e[e.m == 1][["lic","ruc"]].rename(columns={"ruc": "ruc_m"})
    p = e.loc[e.lic.isin(set(mk.lic)), ["lic","ruc"]].merge(mk, on="lic"); p = p[p.ruc.astype(str) != p.ruc_m.astype(str)]
    out["sanc_dist"] = p.groupby("ruc", observed=True).ruc_m.nunique(); out["sanc_share"] = out.sanc_lic / out.vol_of
    out.index = out.index.astype(str); return out.fillna(0)

def feats(c):
    cut = pd.Timestamp(c); first = sanciones()
    A = pd.read_pickle(CA / "adj.pkl"); F = vars_abc(A, first, cut); del A
    o = pd.read_pickle(CA / "of.pkl"); e = o[o.f <= cut].copy(); del o
    e["lic"] = e.lic.cat.remove_unused_categories(); e["ruc"] = e.ruc.cat.remove_unused_categories()
    sanc = set(first[first <= cut].index)
    D = expos(e, sanc)
    dens = e.ruc.isin(sanc).groupby(e.mkt, observed=True).mean(); e["d"] = e.mkt.map(dens).astype(float)
    e["w"] = (e["cat"] == "works").astype(float); e["gd"] = (e["cat"] == "goods").astype(float)
    g = e.groupby("ruc", observed=True)
    L = pd.DataFrame({"bid_med": g.nb.mean(), "compet_tot": g.nb.sum() - g.size(), "o_antig": (cut - g.f.min()).dt.days, "o_recencia": (cut - g.f.max()).dt.days,
                      "o_dens": g.d.mean(), "o_n_mkt": g.mkt.nunique(), "o_n_dep": g.dep.nunique(), "o_sh_works": g.w.mean(), "o_sh_goods": g.gd.mean()})
    L.index = L.index.astype(str)
    F = F.join(D.reindex(F.index).fillna(0)).join(L.reindex(F.index))
    # placebo: tantas empresas no sancionadas como sancionadas reales, del mismo decil de volumen de ofertas y mercado principal
    mm = e.groupby(["ruc","mkt"], observed=True).size().rename("n").reset_index().sort_values(["n","mkt"], ascending=[False, True]).drop_duplicates("ruc")
    prin = pd.Series(mm.mkt.astype(str).values, index=mm.ruc.astype(str).values)
    dec = pd.qcut(D.vol_of.rank(method="first"), 10, labels=False).astype(str); st = dec + "|" + prin.reindex(dec.index)
    es = st.index.isin(sanc); tgt = st[es].value_counts(); pools = {k: v.index.values for k, v in st[~es].groupby(st[~es])}
    nreal = int(es.sum()); sel = []
    for r in range(N_PLAC):
        rng = np.random.default_rng(200 + r); pl = set()
        for k, n in tgt.items():
            if k in pools: pl |= set(rng.choice(pools[k], size=min(n, len(pools[k])), replace=False))
        sel.append(len(pl)); X = expos(e, pl)[EXPO].reindex(F.index).fillna(0); F = F.join(X.add_suffix(f"_p{r}"))
    F.to_pickle(CA / f"feats_{c}.pkl")
    print(c, F.shape, "| sancionados reales que ofertaron:", nreal, "| placebos:", sel, "| con ofertas: %.1f%%" % (100*(F.vol_of > 0).mean()))

def grupo(idx, p):
    """Partición 0 = la del notebook; las demás cambian la sal del hash. Un RUC nunca está en ambos lados."""
    # MD5 y no CRC32 con sal: CRC32 es lineal y cambiar la sal devuelve la misma partición
    if p == 0: return np.array([zlib.crc32(r.encode()) % 2 for r in idx])
    return np.array([hashlib.md5(f"p{p}-{r}".encode()).digest()[0] % 2 for r in idx])

def etiqueta(idx, first, cut, hor):
    f = first.reindex(idx); return ((f > cut) & (f <= hor)).astype(int).values

def train(c, lim=165):
    from sklearn.ensemble import HistGradientBoostingClassifier
    t0 = time.time(); first = sanciones(); ctr = PARES[c]; cte = pd.Timestamp(c); hor = cte + pd.DateOffset(years=2)
    Tr, Te = pd.read_pickle(CA / f"feats_{ctr}.pkl"), pd.read_pickle(CA / f"feats_{c}.pkl")
    ytr, yte = etiqueta(Tr.index, first, pd.Timestamp(ctr), cte), etiqueta(Te.index, first, cte, hor)
    fn = CA / f"scores_{c}.pkl"; S = pd.read_pickle(fn) if fn.exists() else {"y": yte, "idx": Te.index, "s": {}}
    sp = {k: (v, None) for k, v in SPECS.items()}
    for r in range(N_PLAC): sp[f"P{r}"] = (E_ + EXPO, r)
    falta = 0
    for p in range(N_PART):
        gtr, gte = grupo(Tr.index, p), grupo(Te.index, p)
        for n, (cols, r) in sp.items():
            for lado in (0, 1):                                  # entrena en un lado, prueba en el otro
                if (p, n, lado) in S["s"]: continue
                if time.time() - t0 > lim: falta += 1; continue
                ren = (lambda X: X[cols]) if r is None else (lambda X: X[[x + f"_p{r}" if x in EXPO else x for x in cols]])
                catf = [i for i, x in enumerate(cols) if x in ("m_dep","m_cat")] or None
                m = HistGradientBoostingClassifier(categorical_features=catf, **HGB).fit(ren(Tr)[gtr == lado].values, ytr[gtr == lado])
                S["s"][(p, n, lado)] = m.predict_proba(ren(Te)[gte != lado].values)[:, 1].astype(np.float64)
    pd.to_pickle(S, fn); print(c, f"entren. n={len(Tr)} pos={ytr.sum()} | prueba n={len(Te)} pos={yte.sum()} | hechos {len(S['s'])}, faltan {falta} | {time.time()-t0:.0f}s")

def _lift(y, w, k):
    """lift@k ponderado; y, w ya ordenados por puntaje descendente. w: (réplicas, n)."""
    cw = np.cumsum(w, 1); top = cw <= k * cw[:, -1:]
    return ((w*top) @ y / (w*top).sum(1)) / ((w @ y) / cw[:, -1])

def boot(c):
    from sklearn.metrics import roc_auc_score, average_precision_score
    filas, dif = [], []; KS = (0.01, 0.05, 0.10, 0.20)
    if True:
        S = pd.read_pickle(CA / f"scores_{c}.pkl"); y, idx = S["y"], S["idx"]; n = len(y); rng = np.random.default_rng(0)
        esp = list(SPECS) + [f"P{r}" for r in range(N_PLAC)]
        W = rng.multinomial(n, np.ones(n)/n, size=B).astype(np.float32)     # mismas réplicas para todos los modelos (pareado)
        pt = {e: {k: [] for k in KS} for e in esp}; bt = {e: {k: np.zeros(B) for k in (0.01, 0.10)} for e in esp}; auc = {e: [] for e in esp}; ap = {e: [] for e in esp}
        for p in range(N_PART):
            g = grupo(idx, p)
            for lado in (0, 1):
                t = np.where(g != lado)[0]; yy = y[t].astype(np.float32); Wt = W[:, t]
                for e in esp:
                    s = S["s"][(p, e, lado)]; o = np.argsort(-s, kind="stable"); ys = yy[o]
                    auc[e].append(roc_auc_score(yy, s)); ap[e].append(average_precision_score(yy, s)/yy.mean())
                    for k in KS: m = int(round(len(t)*k)); pt[e][k].append(ys[:m].mean()/yy.mean())
                    wo = Wt[:, o]
                    for k in (0.01, 0.10): bt[e][k] += _lift(ys, wo, k)/(2*N_PART)
        def agg(e, k): return np.mean(pt[e][k])
        for e in SPECS:
            lo, hi = np.percentile(bt[e][0.10], [2.5, 97.5])
            filas.append({"corte": c, "modelo": e, "n": n, "positivos": int(y.sum()), "AUC": np.mean(auc[e]), "AP/base": np.mean(ap[e]), **{f"lift@{int(k*100)}%": agg(e, k) for k in KS},
                          "captura@10%": agg(e, .10)*.10, "lift10_inf": lo, "lift10_sup": hi})
        P = [f"P{r}" for r in range(N_PLAC)]
        filas.append({"corte": c, "modelo": "P", "n": n, "positivos": int(y.sum()), "AUC": np.mean([np.mean(auc[q]) for q in P]), "AP/base": np.mean([np.mean(ap[q]) for q in P]),
                      **{f"lift@{int(k*100)}%": np.mean([agg(q, k) for q in P]) for k in KS}, "captura@10%": np.mean([agg(q, .10) for q in P])*.10})
        for a, b in [("A","B"),("B","C"),("C","D"),("A","D"),("C","E"),("E","F"),("A","E"),("A","F"),("E","P"),("P","F")]:
            for k in (0.01, 0.10):
                f = lambda e: (np.mean([bt[q][k] for q in P], 0), np.mean([agg(q, k) for q in P])) if e == "P" else (bt[e][k], agg(e, k))
                (b1, p1), (b2, p2) = f(a), f(b); lo, hi = np.percentile(b2 - b1, [2.5, 97.5])
                dif.append({"corte": c, "comparacion": f"{a}->{b}", "metrica": f"lift@{int(k*100)}%", "diferencia": p2 - p1, "ic_inf": lo, "ic_sup": hi, "excluye_0": "si" if lo > 0 or hi < 0 else "no"})
    pd.to_pickle((pd.DataFrame(filas), pd.DataFrame(dif)), CA / f"boot_{c}.pkl"); print(c, "ok")

def report():
    R_ = [pd.read_pickle(CA / f"boot_{c}.pkl") for c in PARES]; M, Di = pd.concat([x[0] for x in R_]), pd.concat([x[1] for x in R_])
    M.round(4).to_csv("results/robustez_metricas.csv", index=False); Di.round(4).to_csv("results/robustez_contrastes.csv", index=False)
    print(M.round(3).to_string(index=False)); print(Di.round(2).to_string(index=False))

if __name__ == "__main__":
    a = sys.argv[1:]
    {"base": base, "feats": feats, "train": train, "boot": boot, "report": report}[a[0]](*([a[1]] + [int(x) for x in a[2:]] if len(a) > 1 else []))
