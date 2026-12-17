import numpy as np, pandas as pd, streamlit as st
import datos as D, graficos as G
T = D.proveedores("retrospectiva"); n = len(T); tot = int(T.sancionado_despues.sum())
st.title("¿Qué tan bien prioriza el sistema?")
st.write(f"Se ordenó a {D.num(n)} proveedores con datos hasta el 30/09/2024 y se comparó con lo que pasó después: {D.num(tot)} fueron sancionados en los dos años siguientes. Ningún proveedor fue evaluado por un modelo que lo hubiera visto en su entrenamiento.")
k = st.slider("Capacidad de revisión (% de proveedores que se pueden revisar)", 1, 50, 10, format="%d %%")
m = int(round(n * k / 100)); hit = lambda col: int(T.sancionado_despues[T[col] <= m].sum()); s, vol, az = hit("posicion"), hit("posicion_volumen"), m * tot / n
c = st.columns(4)
c[0].metric("Proveedores a revisar", D.num(m))
c[1].metric("Futuros sancionados encontrados", D.num(s), help=f"De un total de {D.num(tot)}.")
c[2].metric("Si se revisa solo por volumen", D.num(vol), help="Criterio de comparación: revisar primero a quienes más contratan.")
c[3].metric("Si se revisa al azar", D.num(az))
st.markdown(f"Revisando el **{k} %**, el sistema encuentra el **{D.num(100*s/tot, 1)} %** de los futuros sancionados: {D.num(s/az, 1)} veces lo esperado al azar y {D.num(abs(s-vol))} {'más' if s >= vol else 'menos'} que el criterio de volumen.")
g = np.arange(0, 50.5, .5); filas = []
for nom, col in (("Sistema", "posicion"), ("Solo volumen", "posicion_volumen")):
    ac = np.concatenate([[0], np.cumsum(T.sort_values(col).sancionado_despues.values)]) * 100 / tot
    filas.append(pd.DataFrame({"pct": g, "captura": ac[np.round(g * n / 100).astype(int)], "serie": nom}))
st.altair_chart(G.curva_captura(pd.concat(filas + [pd.DataFrame({"pct": g, "captura": g, "serie": "Al azar"})]), k), width="stretch")
st.subheader("¿Se sostiene en otros periodos?")
C = D.cortes().pivot(index="corte", columns="modelo", values=["captura@10%", "positivos"]); Z = pd.DataFrame({"corte": pd.to_datetime(C.index).strftime("%d/%m/%Y"), "pos": C[("positivos", "D")].astype(int).values, "vol": 100 * C[("captura@10%", "A")].values, "sis": 100 * C[("captura@10%", "D")].values}); Z["dif"] = Z.sis - Z.vol
pc = lambda t: st.column_config.NumberColumn(t, format="%.1f")
st.dataframe(Z, hide_index=True, width="stretch", column_config={"corte": "Datos hasta", "pos": st.column_config.NumberColumn("Sancionados después", format="localized"), "vol": pc("Solo volumen (%)"), "sis": pc("Sistema (%)"), "dif": pc("Diferencia (puntos)")})
st.caption("Porcentaje de futuros sancionados encontrados al revisar el 10 %, promedio de 10 pruebas por fecha. La ventaja sobre el volumen se distingue del azar en las cuatro fechas. Los periodos se solapan en parte, así que no son cuatro pruebas independientes. Las cifras de 2024 difieren un poco de las de arriba porque allí se promedian los puntajes de varios modelos.")
