# Priorización del riesgo de proveedores del Estado peruano

Trabajo del curso Tesis 1 · Ingeniería de Software · Universidad Nacional Mayor de San Marcos
**Autor:** Francisco Javier Abad Huaman · **Asesor:** Jose Alfredo Herrera Quispe

Un modelo de machine learning ordena a los proveedores del Estado para decidir a quién revisar primero. Usa datos abiertos de contratos, ofertas y sanciones.

**Resultado principal.** Al revisar el 10 % de los proveedores, el modelo encuentra entre 39 % y 50 % de los que fueron sancionados en los dos años siguientes. Ordenar solo por volumen de contratos encuentra entre 29 % y 42 %. La prueba se repitió en cuatro fechas, con empresas que el modelo no había visto.

> Un puntaje alto significa «revisar primero». No es una acusación ni una probabilidad, y el sistema no detecta corrupción.

## Contenido

| Material | Enlace |
|---|---|
| Artículo (formato IEEE, IMRAD) | [documentos/articulo_ieee.pdf](documentos/articulo_ieee.pdf) |
| Notebook del modelo completo | [notebooks/01_modelo_completo.ipynb](notebooks/01_modelo_completo.ipynb) |
| Notebook con el resumen de resultados | [notebooks/02_resumen_resultados.ipynb](notebooks/02_resumen_resultados.ipynb) |
| Datos procesados | [datos/](datos) |
| Scripts de extracción y modelado | [scripts/](scripts) |
| Aplicación web | [app/](app) |
| Video explicativo | [presentacion/video_documental.mp4](presentacion/video_documental.mp4) |
| Presentación de la aplicación | [presentacion/presentacion_app.pdf](presentacion/presentacion_app.pdf) |
| Plan de tesis | [documentos/plan_de_tesis.pdf](documentos/plan_de_tesis.pdf) |

## Cómo ejecutarlo

Notebooks (Python 3.10 a 3.13, unos 3 minutos):

```
pip install -r requirements.txt
jupyter notebook notebooks/01_modelo_completo.ipynb
```

Con otra versión de scikit-learn los resultados cambian un poco.

Aplicación web:

```
cd app
pip install -r requirements.txt
streamlit run app.py
```

## Datos

`datos/variables_<fecha>.csv.gz` tiene una fila por proveedor: 21 variables calculadas solo con hechos anteriores a esa fecha, `sancionado_2a` (1 si recibió su primera sanción en los dos años siguientes) y cinco columnas `grupo_*` que separan entrenamiento y prueba. `datos/resumen_proveedores.csv` es la lista ordenada con datos hasta el 30/09/2024.

Los datos originales no están aquí por su tamaño. Se descargan de sus fuentes oficiales:

- Contrataciones en formato OCDS del OECE: [Open Contracting Partnership, publicación 135](https://data.open-contracting.org/en/publication/135) (CC BY 4.0)
- Listado de Ofertantes y Consorcios: [portal CONOSCE](https://bi.seace.gob.pe/pentaho/api/repos/%3Apublic%3Aportal%3Adatosabiertos.html/content?userid=public&password=key)
- Sanciones: [Registro Nacional de Proveedores](https://www.rnp.gob.pe/consultasenlinea/inhabilitados/)

Los scripts conservan la numeración del proyecto; faltan los que correspondían a pruebas descartadas. Esperan los datos originales en una carpeta `data/`.

**Privacidad.** Cada proveedor figura con un código en lugar de su RUC. Es una seudonimización, no una anonimización: alguien podría volver a identificar a un proveedor al cruzar las fuentes públicas. No uses estos datos para señalar empresas.

## Límites

La evidencia sobre el aporte de las ofertas es preliminar. Los periodos de prueba se solapan en parte, el registro de sanciones no está completo para los años antiguos y no se compararon otros algoritmos. El detalle está en el artículo.

## Uso de inteligencia artificial

Se usó Claude (Anthropic) en la redacción, el código, los análisis y las figuras. La narración del video usa una voz sintética.
