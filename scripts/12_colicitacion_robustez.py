"""Punto 1: robustez de la señal de co-licitación.
Modos:
  prep           -> cachea ofertas RUC11 (lic, ruc, fecha) en data/conosce_extra/ofertas.pkl
  run <CORTE>    -> features con historial < CORTE, etiqueta = 1.a sanción en [CORTE, CORTE+3a)
                    compara modelos (volumen / +controles / +exposición a sancionados / +placebo)
"""
import sys, numpy as np, pandas as pd
from pathlib import Path
OF = Path('data/conosce_extra/ofertas.pkl')
OUT = Path('results/p1_colicitacion_robustez.csv')

def prep():
    d = pd.read_csv('data/conosce_extra/postores_2018_2026.csv.gz', dtype=str)
    d['f'] = pd.to_datetime(d.fecha_presentacion_propuesta.fillna(d.fechaconvocatoria), errors='coerce')
    d['lic'] = d.codigo_convocatoria + '-' + d.n_item.fillna('1')
    d = d[d.ruc_codigo_postor.str.len() == 11][['lic', 'ruc_codigo_postor', 'f']].dropna()
    d = d.drop_duplicates(['lic', 'ruc_codigo_postor'])
    d.columns = ['lic', 'ruc', 'f']
    d['lic'] = d.lic.astype('category'); d['ruc'] = d.ruc.astype('category')
    d.to_pickle(OF); print('ofertas RUC11:', len(d), 'lics', d.lic.nunique(), 'rucs', d.ruc.nunique())

def exposicion(e, conjunto, nombre):
    """e: ofertas (lic, ruc). conjunto: set de RUC 'marcados'. Devuelve por ruc:
    n lic con >=1 competidor marcado, share, n competidores marcados distintos."""
    e = e.copy(); e['m'] = e.ruc.isin(conjunto).astype(np.int32)
    tot = e.groupby('lic', observed=True).m.transform('sum')
    e['otros'] = tot - e.m
    g = e.groupby('ruc', observed=True)
    r = pd.DataFrame({f'{nombre}_lic': g.otros.apply(lambda x: (x > 0).sum())})
    # competidores marcados distintos
    mk = e[e.m == 1][['lic', 'ruc']].rename(columns={'ruc': 'ruc_m'})
    lic_m = set(mk.lic)
    p = e[e.lic.isin(lic_m)][['lic', 'ruc']].merge(mk, on='lic')
    p = p[p.ruc.astype(str) != p.ruc_m.astype(str)]
    r[f'{nombre}_dist'] = p.groupby('ruc', observed=True).ruc_m.nunique()
    return r.fillna(0)

def run(cut):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import average_precision_score
    CUT = pd.Timestamp(cut); END = CUT + pd.DateOffset(years=3)
    o = pd.read_pickle(OF)
    e = o[o.f < CUT].copy(); e['lic'] = e.lic.cat.remove_unused_categories(); e['ruc'] = e.ruc.cat.remove_unused_categories()
    s = pd.read_csv('results/sanciones_normalizadas.csv', dtype=str); s['inicio'] = pd.to_datetime(s.inicio, errors='coerce')
    first = s.groupby('ruc').inicio.min()
    antes = set(first[first < CUT].index); fut = set(first[(first >= CUT) & (first < END)].index)
    # controles de exposición
    nb = e.groupby('lic', observed=True).ruc.transform('size')
    e['nb'] = nb
    g = e.groupby('ruc', observed=True)
    X = pd.DataFrame({'vol': g.lic.nunique(), 'bid_med': g.nb.mean(), 'compet_tot': g.nb.sum() - g.size(),
                      'antig_d': (CUT - g.f.min()).dt.days, 'recencia_d': (CUT - g.f.max()).dt.days})
    X.index = X.index.astype(str)
    X = X[~X.index.isin(antes)]
    # exposición real
    ex = exposicion(e, antes, 'sanc'); ex.index = ex.index.astype(str)
    X = X.join(ex).fillna(0); X['sanc_share'] = X.sanc_lic / X.vol
    # placebo: mismo n.º de empresas, emparejadas por decil de volumen dentro de las que licitaron
    vol_all = g.lic.nunique(); vol_all.index = vol_all.index.astype(str)
    dec = pd.qcut(vol_all.rank(method='first'), 10, labels=False)
    tgt = dec[dec.index.isin(antes)].value_counts()
    rng = np.random.default_rng(7); pl = set()
    cand = dec[~dec.index.isin(antes)]
    for k, n in tgt.items():
        pool = cand[cand == k].index.values
        pl |= set(rng.choice(pool, size=min(n, len(pool)), replace=False))
    ep = exposicion(e, pl, 'plac'); ep.index = ep.index.astype(str)
    X = X.join(ep).fillna(0); X['plac_share'] = X.plac_lic / X.vol
    y = X.index.isin(fut).astype(int)
    print(f'corte {cut}: n={len(X)} positivos={y.sum()} base={y.mean()*100:.2f}% | sancionados marcados={len(antes&set(vol_all.index))} placebo={len(pl)}')
    base_cols = ['vol']; ctrl = ['vol', 'bid_med', 'compet_tot', 'antig_d', 'recencia_d']
    sets = {'M0 volumen': base_cols, 'M1 +controles exposicion': ctrl,
            'M2 +co-licit. sancionados': ctrl + ['sanc_lic', 'sanc_dist', 'sanc_share'],
            'M2p +co-licit. PLACEBO': ctrl + ['plac_lic', 'plac_dist', 'plac_share']}
    L = lambda Z: np.log1p(Z.clip(lower=0))
    skf = StratifiedKFold(5, shuffle=True, random_state=1); rows = []
    for alg in ['logit', 'hgb']:
        for nm, cols in sets.items():
            Z = L(X[cols]) if alg == 'logit' else X[cols]
            mdl = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)) if alg == 'logit' else HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=1)
            p = cross_val_predict(mdl, Z, y, cv=skf, method='predict_proba')[:, 1]
            o_ = np.argsort(-p); r = {'corte': cut, 'alg': alg, 'modelo': nm, 'AP': average_precision_score(y, p) / y.mean()}
            for k in [0.01, 0.05, 0.10]:
                n = int(len(y) * k); r[f'lift@{int(k*100)}%'] = y[o_[:n]].mean() / y.mean()
            rows.append(r)
    R = pd.DataFrame(rows); print(R.round(2).to_string(index=False))
    # tasa por quintil de volumen x exposición (real y placebo)
    X['y'] = y; X['vq'] = pd.qcut(X.vol.rank(method='first'), 5, labels=['Q1','Q2','Q3','Q4','Q5'])
    for c in ['sanc', 'plac']:
        X['ex'] = np.where(X[f'{c}_lic'] == 0, 'no', 'si')
        t = X.pivot_table(index='vq', columns='ex', values='y', aggfunc='mean', observed=True) * 100
        print(f'tasa % por quintil de volumen, exposición {c}:'); print(t.round(2).T.to_string())
    old = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
    if len(old): old = old[old.corte != cut]
    pd.concat([old, R]).to_csv(OUT, index=False)

if __name__ == '__main__':
    prep() if sys.argv[1] == 'prep' else run(sys.argv[2])
