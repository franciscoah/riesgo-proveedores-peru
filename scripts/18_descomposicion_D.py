"""Análisis exploratorio (posterior a ver los resultados de 17): ¿de dónde sale la mejora de C a D?
  G  = C + vol_of (solo número de licitaciones)      H = C + actividad de licitación completa, sin mercado
  DP = D con sancionados placebo (mismo volumen y mercado). D - G y D - DP = aporte de "con quién" licita.
Uso: python3 scripts/18_descomposicion_D.py <CORTE_TEST> ; sin argumentos junta las tablas."""
import sys, importlib.util as u, numpy as np, pandas as pd
from pathlib import Path
s = u.spec_from_file_location("r17", Path(__file__).with_name("17_robustez_cortes.py")); R = u.module_from_spec(s); s.loader.exec_module(R)
def main(c):
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB
    first = R.sanciones(); ctr = R.PARES[c]; cte = pd.Timestamp(c)
    Tr, Te = pd.read_pickle(R.CA/f"feats_{ctr}.pkl"), pd.read_pickle(R.CA/f"feats_{c}.pkl"); ytr = R.etiqueta(Tr.index, first, pd.Timestamp(ctr), cte)
    S = pd.read_pickle(R.CA/f"scores_{c}.pkl"); y = S["y"]; n = len(y)
    sp = {"G": R.FULL+["vol_of"], "H": R.FULL+R.LICIT, **{f"DP{r}": R.FULL+["vol_of"]+[x+f"_p{r}" for x in R.EXPO] for r in range(R.N_PLAC)}}
    esp = ["C","D","E","F"]+list(sp); W = np.random.default_rng(0).multinomial(n, np.ones(n)/n, size=400).astype(np.float32)
    pt = {e: [] for e in esp}; ap = {e: [] for e in esp}; bt = {e: 0 for e in esp}
    from sklearn.metrics import average_precision_score as AP
    for p in range(R.N_PART):
        gtr, gte = R.grupo(Tr.index, p), R.grupo(Te.index, p)
        for l in (0, 1):
            t = np.where(gte != l)[0]; yy = y[t].astype(np.float32); Wt = W[:, t]
            for e in esp:
                sc = HGB(**R.HGB).fit(Tr[sp[e]][gtr == l].values, ytr[gtr == l]).predict_proba(Te[sp[e]].values[t])[:, 1] if e in sp else S["s"][(p, e, l)]
                o = np.argsort(-sc, kind="stable"); ys = yy[o]; pt[e].append(ys[:int(round(len(t)*.1))].mean()/yy.mean()); ap[e].append(AP(yy, sc)/yy.mean()); bt[e] = bt[e] + R._lift(ys, Wt[:, o], .1)/(2*R.N_PART)
    q = [f"DP{r}" for r in range(R.N_PLAC)]
    for d in (pt, ap, bt): d["DP"] = np.mean([d[x] for x in q], 0)
    out = [{"corte": c, "comparacion": f"{a}->{b}", "d_lift10": np.mean(pt[b])-np.mean(pt[a]), "ic_inf": np.percentile(bt[b]-bt[a], 2.5), "ic_sup": np.percentile(bt[b]-bt[a], 97.5), "d_AP_base": np.mean(ap[b])-np.mean(ap[a])}
           for a, b in [("C","G"),("G","D"),("DP","D"),("G","H"),("H","E"),("D","F")]]
    pd.DataFrame(out).to_csv(R.CA/f"descomp_{c}.csv", index=False)
    print(c, {e: (round(np.mean(pt[e]), 2), round(np.mean(ap[e]), 2)) for e in ["C","G","DP","D","H","E","F"]})
if len(sys.argv) > 1: main(sys.argv[1])
else:
    T = pd.concat([pd.read_csv(R.CA/f"descomp_{c}.csv") for c in R.PARES]).round(3); T.to_csv("results/robustez_descomposicion_D.csv", index=False); print(T.to_string(index=False))
