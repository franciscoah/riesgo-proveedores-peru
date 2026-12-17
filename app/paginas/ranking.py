import streamlit as st
import datos as D
v = st.session_state["vista"]; T = D.proveedores(v)
st.title("Ranking de proveedores")
c = st.columns([1.3, 1.3, 1, 1])
niv = c[0].multiselect("Nivel de riesgo", D.NIVELES, default=["Muy alto", "Alto"])
dep = c[1].multiselect("Departamento principal", sorted(T.departamento.unique()), placeholder="Todos")
rub = c[2].multiselect("Rubro principal", sorted(T.rubro.unique()), placeholder="Todos")
mn = c[3].number_input("Mínimo de adjudicaciones", 1, value=1, step=1)
F = T[T.nivel.isin(niv or D.NIVELES) & (T.n_adj >= mn)]
if dep: F = F[F.departamento.isin(dep)]
if rub: F = F[F.rubro.isin(rub)]
F = F.assign(monto=(10 ** F.lm_sum).round())
cols = {"posicion": "Puesto", "id": "Código", "nivel": "Nivel", "departamento": "Departamento", "rubro": "Rubro", "n_adj": "Adjudicaciones", "vol_of": "Ofertas", "n_ent": "Entidades", "monto": "Monto adjudicado (S/)"}
if F.empty:
    st.info("Ningún proveedor cumple estos filtros. Amplía el nivel o quita un filtro."); st.stop()
VER = 1000; S = F.head(VER).reset_index(drop=True)
st.write(f"**{D.num(len(F))}** proveedores" + (f"; se muestran los {D.num(VER)} de mayor riesgo." if len(F) > VER else ".") + " Marca una fila para abrir su ficha.")
conf = {k: st.column_config.NumberColumn(n, format="localized") if k in ("posicion", "n_adj", "vol_of", "n_ent", "monto") else n for k, n in cols.items()}
zona = st.container()   # los botones van arriba, pero dependen de la fila marcada abajo
sel = st.dataframe(S[list(cols)], hide_index=True, height=520, width="stretch", column_config=conf, on_select="rerun", selection_mode="single-row", key=f"tabla_{v}")
fila = sel.selection.rows
b = zona.columns([1.2, 1.2, 3])
if b[0].button("Abrir ficha", type="primary", icon=":material/description:", disabled=not fila, width="stretch"):
    st.session_state["prov"] = S.id[fila[0]]; st.switch_page("paginas/ficha.py")
b[1].download_button("Descargar lista (CSV)", lambda: F[list(cols)].rename(columns=cols).to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"), f"ranking_{v}.csv", "text/csv", icon=":material/download:", width="stretch")
