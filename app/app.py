"""Priorización de riesgo de proveedores del Estado — prototipo de tesis.
Ejecutar desde la carpeta app:  streamlit run app.py   (o doble clic en iniciar_app.bat)"""
import streamlit as st
from datos import VISTAS

st.set_page_config(page_title="Priorización de riesgo de proveedores", page_icon=":material/manage_search:", layout="wide")
P = "paginas/"
paginas = [st.Page(P + "panorama.py", title="Panorama", icon=":material/dashboard:", default=True),
           st.Page(P + "ranking.py", title="Ranking", icon=":material/format_list_numbered:"),
           st.Page(P + "ficha.py", title="Ficha del proveedor", icon=":material/description:"),
           st.Page(P + "desempeno.py", title="Desempeño", icon=":material/insights:"),
           st.Page(P + "metodologia.py", title="Metodología", icon=":material/menu_book:")]
nav = st.navigation(paginas)
# Estilo: en pantallas angostas (proyector, ventana dividida) las columnas bajan de línea en vez de cortarse.
st.html("""<style>
[data-testid=InputInstructions]{display:none}
[data-testid=stMainBlockContainer]{padding-top:3.5rem}
[data-testid=stMetricLabel] *{white-space:normal;overflow:visible;text-overflow:clip}
@media (max-width:1150px){
  [data-testid=stHorizontalBlock]{flex-wrap:wrap}
  [data-testid=stColumn]{min-width:calc(50% - 1rem)}
  [data-testid=stColumn]:has([data-testid=stVegaLiteChart]),[data-testid=stColumn]:has([data-testid=stDataFrame]),[data-testid=stColumn]:has([data-testid=stMarkdownContainer] ul){min-width:100%}
}
</style>""")
# La elección se guarda fuera del control: st.switch_page reinicia el valor interno de los controles.
st.session_state.setdefault("vista_txt", list(VISTAS)[0])
st.session_state["_vista"] = st.session_state["vista_txt"]
def _guardar(): st.session_state["vista_txt"] = st.session_state["_vista"]
with st.sidebar:
    st.selectbox("Fecha de los datos", list(VISTAS), key="_vista", on_change=_guardar, help="La vista retrospectiva muestra el ranking como se habría visto en 2024. Sirve para comprobar el resultado, porque ya se sabe quién fue sancionado después.")
    st.caption("Prioriza revisiones; no acusa. Un riesgo alto significa «revisar primero», no que exista una falta. Los proveedores se muestran con un código.")
st.session_state["vista"] = VISTAS[st.session_state["vista_txt"]]
nav.run()
