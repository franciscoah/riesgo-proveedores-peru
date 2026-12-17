"""Gráficos de la app (Altair). Un solo lugar para colores y estilo."""
import math
import altair as alt
import pandas as pd
from datos import NIVELES, num

AZUL, NARANJA, ROJO, TINTA, TINTA2, GRILLA = "#257de0", "#f47230", "#ec4647", "#191919", "#666666", "#e7e7e7"
COLOR_NIVEL = {"Muy alto": "#0e3d7e", "Alto": "#1b64be", "Medio": "#338ced", "Bajo": "#84b9f3"}   # rampa ordinal de un tono
MILES = "replace(format(datum.value, ',.0f'), regexp(',', 'g'), '.')"


def _estilo(c, alto):
    return (c.properties(height=alto).configure_view(stroke=None)
            .configure_axis(labelColor=TINTA2, titleColor=TINTA2, gridColor=GRILLA, domainColor="#c2c2c2", tickColor="#c2c2c2", labelFontSize=12, titleFontSize=12, titleFontWeight="normal", labelLimit=320)
            .configure_legend(labelColor=TINTA2, title=None, orient="top", labelFontSize=12))


def barras_h(df, cat, val, texto, color=AZUL, tip=None, orden=None, alto=None):
    b = alt.Chart(df).encode(y=alt.Y(f"{cat}:N", sort=orden or list(df[cat]), title=None, axis=alt.Axis(ticks=False, domain=False)),
                             x=alt.X(f"{val}:Q", axis=None, scale=alt.Scale(domain=[0, float(df[val].max()) * 1.18 or 1])), tooltip=tip or [cat, texto])
    col = alt.Color(f"{cat}:N", scale=alt.Scale(domain=list(color), range=list(color.values())), legend=None) if isinstance(color, dict) else alt.value(color)
    return _estilo(b.mark_bar(size=20, cornerRadiusEnd=4).encode(color=col) + b.mark_text(align="left", dx=6, color=TINTA, fontSize=12).encode(text=f"{texto}:N"), alto or 34 * len(df) + 10)


def motivos(m):
    """Contribución de cada motivo al puntaje: derecha sube el riesgo, izquierda lo baja."""
    d = m.assign(efecto=m.contribucion.gt(0).map({True: "Sube el riesgo", False: "Baja el riesgo"}), peso=m.contribucion.map(lambda v: f"{'+' if v > 0 else '−'}{num(abs(v), 2)}"))
    L = max(1.0, d.contribucion.abs().max()) * 1.25
    b = alt.Chart(d).encode(y=alt.Y("concepto:N", sort=list(d.concepto), title=None, axis=alt.Axis(ticks=False, domain=False)),
                            x=alt.X("contribucion:Q", title=None, scale=alt.Scale(domain=[-L, L]), axis=alt.Axis(labels=False, ticks=False, grid=False)),
                            tooltip=[alt.Tooltip("concepto:N", title="Motivo"), alt.Tooltip("hecho:N", title="Dato"), alt.Tooltip("peso:N", title="Peso en el puntaje")])
    barras = b.mark_bar(size=18, cornerRadiusEnd=4).encode(color=alt.Color("efecto:N", scale=alt.Scale(domain=["Sube el riesgo", "Baja el riesgo"], range=[ROJO, AZUL])))
    pos = b.mark_text(align="left", dx=6, color=TINTA, fontSize=12).encode(text="peso:N").transform_filter("datum.contribucion > 0")
    neg = b.mark_text(align="right", dx=-6, color=TINTA, fontSize=12).encode(text="peso:N").transform_filter("datum.contribucion <= 0")
    cero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#c2c2c2").encode(x="x:Q")
    return _estilo(cero + barras + pos + neg, 34 * len(d) + 30)


def columnas_anio(df, val, titulo, texto, color=AZUL, alto=210):
    b = alt.Chart(df).encode(x=alt.X("anio:O", title=None, axis=alt.Axis(labelAngle=0, ticks=False)),
                             y=alt.Y(f"{val}:Q", title=None, axis=alt.Axis(tickCount=4, domain=False, ticks=False, labelExpr=MILES, tickMinStep=1)),
                             tooltip=[alt.Tooltip("anio:O", title="Año"), alt.Tooltip(f"{texto}:N", title=titulo)])
    return _estilo(b.mark_bar(size=24, cornerRadiusEnd=4, color=color), alto)


def red(pid, r):
    """Red de coincidencias: el proveedor al centro y alrededor las empresas con las que más coincidió."""
    r = r.reset_index(drop=True); n = len(r); ang = [2 * math.pi * i / n - math.pi / 2 for i in range(n)]
    N = r.assign(x=[math.cos(a) for a in ang], y=[-math.sin(a) for a in ang], tipo=r.sancionado.map({True: "Ya sancionada a la fecha", False: "Sin sanción registrada"}),
                 lx=[1.4 * math.cos(a) for a in ang], ly=[-1.14 * math.sin(a) for a in ang], x0=0.0, y0=0.0)
    ex = alt.X("x:Q", axis=None, scale=alt.Scale(domain=[-1.75, 1.75])); ey = alt.Y("y:Q", axis=None, scale=alt.Scale(domain=[-1.25, 1.25]))
    tip = [alt.Tooltip("id:N", title="Empresa"), alt.Tooltip("coincidencias:Q", title="Procesos en común"), alt.Tooltip("tipo:N", title="Estado")]
    lin = alt.Chart(N).mark_rule(color="#c2c2c2").encode(x=ex, y=ey, x2="x0:Q", y2="y0:Q", size=alt.Size("coincidencias:Q", scale=alt.Scale(range=[1, 7]), legend=None), tooltip=tip)
    pts = alt.Chart(N).mark_circle(size=330, stroke="white", strokeWidth=2, opacity=1).encode(x=ex, y=ey, tooltip=tip, color=alt.Color("tipo:N", scale=alt.Scale(domain=["Sin sanción registrada", "Ya sancionada a la fecha"], range=[AZUL, NARANJA])))
    txt = alt.Chart(N).mark_text(color=TINTA2, fontSize=11).encode(x="lx:Q", y="ly:Q", text="id:N")
    c = alt.Chart(pd.DataFrame({"x": [0], "y": [0], "t": ["Este proveedor"], "ly": [-0.17]}))
    return _estilo(lin + pts + txt + c.mark_circle(size=620, color=TINTA, opacity=1, stroke="white", strokeWidth=2).encode(x="x:Q", y="y:Q") + c.mark_text(color=TINTA, fontWeight="bold", fontSize=12, stroke="white", strokeWidth=4).encode(x="x:Q", y="ly:Q", text="t:N") + c.mark_text(color=TINTA, fontWeight="bold", fontSize=12).encode(x="x:Q", y="ly:Q", text="t:N"), 400)


def curva_captura(d, k):
    """d: columnas pct, captura, serie. k: porcentaje revisado elegido."""
    dom = ["Sistema", "Solo volumen", "Al azar"]
    d = d.assign(tp=d.pct.map(lambda v: f"{num(v, 1)} %"), tc=d.captura.map(lambda v: f"{num(v, 1)} %"))
    l = alt.Chart(d).mark_line(strokeWidth=2).encode(x=alt.X("pct:Q", title="% de proveedores revisados, de mayor a menor riesgo", scale=alt.Scale(domain=[0, 50]), axis=alt.Axis(grid=False, tickCount=10)), y=alt.Y("captura:Q", title="% de futuros sancionados encontrados", scale=alt.Scale(domain=[0, 100])),
                                                     color=alt.Color("serie:N", scale=alt.Scale(domain=dom, range=[AZUL, NARANJA, "#9a9a9a"])), tooltip=[alt.Tooltip("serie:N", title="Criterio"), alt.Tooltip("tp:N", title="Revisados"), alt.Tooltip("tc:N", title="Encontrados")])
    regla = alt.Chart(pd.DataFrame({"k": [k]})).mark_rule(color=TINTA2, strokeDash=[6, 4], strokeWidth=1.5).encode(x="k:Q")
    cerca = d.assign(dist=(d.pct - k).abs()).sort_values("dist").groupby("serie").head(1)
    p = alt.Chart(cerca).mark_circle(size=90, stroke="white", strokeWidth=2, opacity=1).encode(x="pct:Q", y="captura:Q", color="serie:N")
    return _estilo(l + regla + p, 360)
