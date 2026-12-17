import streamlit as st
st.title("Metodología y límites")
st.subheader("Datos")
st.markdown("""
| Fuente | Qué aporta |
|---|---|
| Contrataciones en formato OCDS (OECE), 2019–2026 | Procesos, adjudicaciones, montos y entidades |
| Listado de Ofertantes (CONOSCE), 2018–2026 | Quién ofertó en cada convocatoria, aunque no ganara |
| Consorcios adjudicados (CONOSCE) | Atribuye cada consorcio a sus empresas |
| Sanciones del Registro Nacional de Proveedores | Inhabilitaciones y multas con su fecha |
""")
st.subheader("Cómo se calcula el puntaje")
st.markdown("""
1. Se resume el historial de cada proveedor **hasta la fecha de los datos**: 21 variables sobre volumen, competencia, entidades y licitación.
2. Un modelo de *gradient boosting* aprende, con datos de dos años antes, qué historiales terminaron en una primera sanción.
3. A cada proveedor lo puntúan cinco modelos que **no lo vieron en su entrenamiento**; se promedia su posición.
4. Los motivos se obtienen con SHAP, que reparte el puntaje entre los datos del proveedor.
""")
st.subheader("Qué no dice el sistema")
st.markdown("""
- **No detecta corrupción.** Las sanciones usadas son administrativas, como presentar documentos falsos o información inexacta.
- **No da una probabilidad.** El nivel indica el puesto en el ranking, no la posibilidad exacta de ser sancionado.
- **Un riesgo bajo no es un certificado.** Quien no fue sancionado pudo simplemente no ser revisado.
- **Gran parte de la señal es volumen.** Quien más contrata y licita está más expuesto; por eso el sistema siempre se compara con ese criterio.
- **La decisión es de una persona.** El ranking ordena la revisión, no la reemplaza.
""")
