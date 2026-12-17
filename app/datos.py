"""Acceso a datos de la app. Lee solo data/app (proveedores con código, sin RUC ni nombre)."""
from pathlib import Path
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent / "data"
VISTAS = {"Retrospectiva (datos a sep. 2024)": "retrospectiva"}   # la versión pública solo incluye la vista ya comprobable
CORTE = {"actual": "30/09/2026", "retrospectiva": "30/09/2024"}
TILDES = {"Ancash": "Áncash", "Apurimac": "Apurímac", "Huanuco": "Huánuco", "Junin": "Junín", "San Martin": "San Martín", "Madre De Dios": "Madre de Dios"}
NIVELES = ["Muy alto", "Alto", "Medio", "Bajo"]
RANGO = {"Muy alto": "1 % superior", "Alto": "del 1 % al 10 %", "Medio": "del 10 % al 30 %", "Bajo": "resto"}


def num(v, d=0):
    """1234.5 -> 1.234,5"""
    return f"{v:,.{d}f}".translate(str.maketrans(",.", ".,"))


def soles(v, corto=False):
    if pd.isna(v): return "sin dato"
    if corto and v >= 1e6: return f"S/ {num(v/1e6, 1 if v < 1e8 else 0)} M"
    if v >= 1e9: return f"S/ {num(v/1e6)} millones"
    return f"S/ {num(v/1e6, 1)} millones" if v >= 1e6 else f"S/ {num(v)}"


@st.cache_data(show_spinner="Cargando proveedores…")
def proveedores(vista):
    T = pd.read_parquet(BASE / vista / "proveedores.parquet")
    return T.assign(departamento=T.departamento.replace(TILDES))


@st.cache_data(max_entries=200, show_spinner=False)
def motivos(vista, pid):
    return pd.read_parquet(BASE / vista / "explicaciones.parquet", filters=[("id", "==", pid)]).sort_values("orden")


@st.cache_data(max_entries=200, show_spinner=False)
def adjudicaciones(vista, pid):
    return pd.read_parquet(BASE / vista / "adjudicaciones.parquet", filters=[("id", "==", pid)])


@st.cache_resource(show_spinner="Cargando ofertas…")
def _ofertas(vista):
    o = pd.read_parquet(BASE / vista / "ofertas.parquet"); o["id"] = o["id"].astype("category")
    return o, set(pd.read_parquet(BASE / vista / "sancionados.parquet").id)


@st.cache_data(max_entries=200, show_spinner=False)
def ofertas_y_rivales(vista, pid):
    """Ofertas por año y empresas con las que más coincidió en las mismas convocatorias."""
    o, sanc = _ofertas(vista)
    if pid not in o["id"].cat.categories: return pd.Series(dtype=int), pd.DataFrame(columns=["id", "coincidencias", "sancionado"])
    m = o[o["id"] == pid]
    r = o.loc[o.proceso.isin(m.proceso) & (o["id"] != pid), "id"].astype(str).value_counts().rename_axis("id").reset_index(name="coincidencias")
    r["sancionado"] = r["id"].isin(sanc)
    return m.groupby("anio").size(), r


@st.cache_data
def cortes():
    return pd.read_parquet(BASE / "cortes.parquet")
