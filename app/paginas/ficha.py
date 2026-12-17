import pandas as pd, streamlit as st
import datos as D, graficos as G
v = st.session_state["vista"]; T = D.proveedores(v)
pid = st.session_state.get("prov")
st.title("Ficha del proveedor")
with st.form("buscar", border=False):
    c = st.columns([2, 1, 3], vertical_alignment="bottom")
    q = c[0].text_input("Código o puesto en el ranking", placeholder="Ejemplo: 25").strip().lower()
    ok = c[1].form_submit_button("Buscar", width="stretch")
if ok and q:
    m = T.id[T.id == q] if not (q.isdigit() and len(q) < 8) else T.id[T.posicion == int(q)]
    if len(m): pid = st.session_state["prov"] = m.iloc[0]
    else: st.warning(f"No hay un proveedor con «{q}» en esta vista. Usa un puesto entre 1 y {D.num(len(T))} o el código de 10 caracteres del ranking. Se mantiene el proveedor anterior.")
if not pid: pid = T.id.iloc[0]
X = T[T.id == pid]
if X.empty:
    st.info(f"El proveedor {pid} no está en esta vista: no tenía adjudicaciones o ya había sido sancionado a esa fecha. Cambia la fecha de los datos o busca otro."); st.stop()
x = X.iloc[0]; A = D.adjudicaciones(v, pid); ofe, riv = D.ofertas_y_rivales(v, pid); M = D.motivos(v, pid)
st.subheader(f"Proveedor {pid} · Riesgo {x.nivel.lower()}")
st.write(f"Puesto {D.num(x.posicion)} de {D.num(len(T))}. Contrata sobre todo en {x.departamento}; rubro principal: {x.rubro.lower()}.")
k = st.columns(4)
k[0].metric("Adjudicaciones", D.num(x.n_adj)); k[1].metric("Monto adjudicado", D.soles(A.monto.sum(), corto=True), help="En millones (M) de soles. Si ganó en consorcio, se cuenta el monto completo de la adjudicación."); k[2].metric("Ofertas presentadas", D.num(x.vol_of)); k[3].metric("Entidades", D.num(x.n_ent))
if v == "retrospectiva" and st.toggle("Mostrar qué pasó después", help="Compara el puntaje de 2024 con lo ocurrido hasta septiembre de 2026.", key=f"revela_{pid}"):
    if x.sancionado_despues: st.warning("**Fue sancionado** en los dos años siguientes a esta fecha.", icon=":material/gavel:")
    else: st.info("**No registra sanción** en los dos años siguientes. Eso no prueba que no haya tenido faltas: pudo no ser revisado.", icon=":material/check_circle:")

st.subheader("Por qué tiene este puntaje")
a, b = st.columns([1.25, 1], gap="large")
a.altair_chart(G.motivos(M), width="stretch")
with b:
    for signo, tit in ((1, "Lo que más sube su riesgo"), (-1, "Lo que más lo baja")):
        m = M[(M.contribucion * signo > 0.02) & (M.hecho != "Sin dato")].head(4 if signo > 0 else 2)
        if len(m):
            st.markdown(f"**{tit}**")
            st.markdown("\n".join(f"- {r.hecho}." + (f" {'Ofertó más' if r.variable == 'vol_of' else 'Es más'} que el {min(99, int(100*r.percentil_valor))} % de los proveedores." if r.percentil_valor >= .75 and r.concepto != "Rubro" and r.variable not in ("recencia_dias", "antig_dias") else "") for r in m.itertuples()).replace("en 0 competía algún proveedor ya sancionado", "en ninguna competía un proveedor ya sancionado").replace(" %", "\u00a0%"))
st.caption("El peso indica cuánto movió cada dato el puntaje del modelo. Es una asociación estadística, no la causa de una sanción ni una prueba contra el proveedor.")

st.subheader("Historial")
an = range(min(2019, int(A.anio.min())), int(D.CORTE[v][-4:]) + 1); H = pd.DataFrame({"anio": list(an)})
H["n"] = H.anio.map(A.groupby("anio").size()).fillna(0); mx = A.groupby("anio").monto.sum(); U, ut = (1e6, "millones de S/") if mx.max() >= 3e6 else (1e3, "miles de S/")
H["m"] = H.anio.map(mx).fillna(0) / U; H["o"] = H.anio.map(ofe).fillna(0)
for s, d in (("n", D.num), ("o", D.num)): H["t" + s] = H[s].map(d)
H["tm"] = (H.m * U).map(D.soles)
h = st.columns(3, gap="large")
for col, s, t in zip(h, ("o", "n", "m"), ("Ofertas presentadas", "Adjudicaciones ganadas", f"Monto adjudicado ({ut})")):
    col.markdown(f"**{t}**"); col.altair_chart(G.columnas_anio(H, s, t, "t" + s), width="stretch")
st.caption(f"{D.CORTE[v][-4:]} llega solo hasta septiembre.")

st.subheader("Entidades con las que más contrata")
E = A.groupby("entidad", observed=True).agg(n=("monto", "size"), monto=("monto", lambda s: round(s.sum())), desde=("anio", "min"), hasta=("anio", "max")).sort_values(["n", "monto"], ascending=False).reset_index(); E["pct"] = 100 * E.n / len(A)
st.dataframe(E.head(10), hide_index=True, width="stretch", column_config={"entidad": st.column_config.TextColumn("Entidad", width="large"), "n": st.column_config.NumberColumn("Adjudicaciones", format="localized"), "monto": st.column_config.NumberColumn("Monto (S/)", format="localized"), "desde": st.column_config.NumberColumn("Desde", format="%d"), "hasta": st.column_config.NumberColumn("Hasta", format="%d"), "pct": st.column_config.ProgressColumn("% de sus adjudicaciones", format="%.0f %%", min_value=0, max_value=100)})
if len(E) > 10: st.caption(f"Se muestran 10 de {D.num(len(E))} entidades.")

st.subheader("Red de co-licitación")
if riv.empty:
    st.info("No hay otras empresas registradas en las convocatorias de este proveedor." if x.vol_of else "Este proveedor no tiene ofertas en el Listado de Ofertantes, así que no se puede armar su red.")
else:
    a, b = st.columns([1.5, 1], gap="large"); top = riv.head(12)
    a.altair_chart(G.red(pid, top), width="stretch")
    with b:
        st.write(f"Coincidió con **{D.num(len(riv))}** empresas en sus convocatorias; **{D.num(riv.sancionado.sum())}** ya tenían una sanción a la fecha de los datos. El gráfico muestra las {len(top)} con más procesos en común.")
        st.dataframe(top.assign(sancionado=top.sancionado.map({True: "Sí", False: "No"})), hide_index=True, width="stretch", height=290 if len(top) > 7 else "auto", column_config={"id": "Empresa", "coincidencias": "Procesos en común", "sancionado": "Ya sancionada"})
    st.caption("Coincidir en una convocatoria es normal y no indica un acuerdo. En las pruebas del modelo, con quién compite la empresa aportó poco por sí solo.")
