import pandas as pd, streamlit as st
import datos as D, graficos as G
v = st.session_state["vista"]; T = D.proveedores(v)
st.title("Priorización de riesgo de proveedores del Estado")
st.write(f"Ordena a los proveedores según su riesgo de recibir una sanción en los dos años siguientes, para decidir a quién revisar primero. Datos hasta el {D.CORTE[v]}.")
c = st.columns(4)
c[0].metric("Proveedores evaluados", D.num(len(T)), help="Con al menos una adjudicación desde 2019 y sin sanción previa a la fecha de los datos.")
c[1].metric("Adjudicaciones analizadas", D.num(T.n_adj.sum()))
c[2].metric("Ofertas analizadas", D.num(T.vol_of.sum()))
c[3].metric("Riesgo alto o muy alto", D.num(T.nivel.isin(["Muy alto", "Alto"]).sum()), help="El 10 % con mayor puntaje.")
a, b = st.columns(2, gap="large")
with a:
    st.subheader("Proveedores por nivel de riesgo")
    n = T.nivel.value_counts().reindex(D.NIVELES).rename_axis("nivel").reset_index(name="n"); n["texto"] = n.n.map(D.num)
    st.altair_chart(G.barras_h(n, "nivel", "n", "texto", G.COLOR_NIVEL), width="stretch")
    st.caption("El nivel depende del puesto en el ranking: " + "; ".join(f"{k.lower()}, {r}" for k, r in D.RANGO.items()) + ".")
with b:
    R = D.proveedores("retrospectiva"); t = R.groupby("nivel").sancionado_despues.mean().reindex(D.NIVELES).mul(100).rename_axis("nivel").reset_index(name="tasa"); t["texto"] = t.tasa.map(lambda x: f"{D.num(x, 1)} %")
    st.subheader("¿El nivel acierta?")
    st.altair_chart(G.barras_h(t, "nivel", "tasa", "texto", G.COLOR_NIVEL), width="stretch")
    st.caption("Porcentaje de cada nivel que fue sancionado en los dos años siguientes. Medido con el ranking de septiembre de 2024.")
st.subheader("Dónde se concentra el riesgo alto y muy alto")
dim = st.segmented_control("Agrupar por", ["Departamento", "Rubro"], default="Departamento") or "Departamento"
col = dim.lower(); g = T.assign(alto=T.nivel.isin(["Muy alto", "Alto"])).groupby(col).alto.agg(["sum", "size", "mean"]).reset_index(); g["pct"] = 100 * g["mean"]
g = g.sort_values("pct", ascending=False); g["texto"] = g.pct.map(lambda x: f"{D.num(x, 1)} %")
h = g.head(12)
st.altair_chart(G.barras_h(h, col, "pct", "texto"), width="stretch")
st.caption(f"Porcentaje de proveedores en riesgo alto o muy alto, según el {col} donde más adjudicaciones tiene cada uno. El promedio general es 10 %." + (" Se muestran los 12 departamentos con mayor porcentaje." if len(g) > 12 else ""))
with st.expander("Ver como tabla"):
    st.dataframe(g[[col, "size", "sum", "pct"]], hide_index=True, column_config={col: dim, "size": st.column_config.NumberColumn("Proveedores", format="localized"), "sum": st.column_config.NumberColumn("Riesgo alto o muy alto", format="localized"), "pct": st.column_config.NumberColumn("%", format="%.1f")})
