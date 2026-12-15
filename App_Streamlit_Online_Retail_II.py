"""Consulta comercial y priorización mensual con el modelo de Online Retail II."""

import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

CARACTERISTICAS = [
    "recencia_dias",
    "frecuencia_facturas_90d",
    "gasto_bruto_90d_gbp",
    "ticket_promedio_90d_gbp",
]
COLUMNAS_CSV = ["id_cliente", *CARACTERISTICAS]
PROBABILIDAD = "probabilidad_sin_recompra_60d"
OBJETIVO = "sin_recompra_60d"
CUPO_INICIAL = 100
MODELO = Path(__file__).resolve().with_name("Modelo_ganador_Online_Retail_II.joblib")
HUELLA_MODELO = "c4d2fd0f77d3233c49ed817c6377f5af192e62ad18a5e5db053a5e400c6310e2"
DEMO_CSV = (
    "id_cliente,fecha_corte,recencia_dias,frecuencia_facturas_90d,"
    "gasto_bruto_90d_gbp,ticket_promedio_90d_gbp\n"
    "1001,2011-10-01,20,3,120.00,40.00\n"
    "1002,2011-10-01,68,1,35.00,35.00\n"
    "1003,2011-10-01,5,5,450.00,90.00\n"
    "1004,2011-10-01,68,1,35.00,35.00\n"
)


class EntradaInvalida(ValueError):
    """Error de entrada con un mensaje apto para la interfaz."""


@st.cache_resource(show_spinner=False)
def cargar_modelo():
    if not MODELO.is_file():
        raise EntradaInvalida(f"Falta {MODELO.name}. Colócalo junto al archivo de la app.")
    if sklearn.__version__ != "1.8.0":
        raise EntradaInvalida("Instala las versiones indicadas en requirements.txt y reinicia la app.")
    if sha256(MODELO.read_bytes()).hexdigest() != HUELLA_MODELO:
        raise EntradaInvalida("El modelo difiere del original. Usa el Joblib verificado de la Etapa 3.")
    # Joblib solo se carga después de comprobar la identidad del modelo entregado.
    pipeline = joblib.load(MODELO)
    estimador = pipeline.named_steps["modelo"]
    if estimador.feature_names_in_.tolist() != CARACTERISTICAS or list(pipeline.classes_) != [0, 1]:
        raise EntradaInvalida("El modelo no coincide con las columnas y clases esperadas.")
    return pipeline


def filas_con_error(mascara):
    numeros = np.flatnonzero(np.asarray(mascara)) + 2
    muestra = ", ".join(str(numero) for numero in numeros[:6])
    return muestra + ("…" if len(numeros) > 6 else "")


def leer_csv(contenido):
    try:
        texto = contenido.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise EntradaInvalida("Guarda el archivo como CSV UTF-8 y vuelve a cargarlo.") from error
    flujo = StringIO(texto, newline="")
    primera_linea = next((linea for linea in flujo if linea.strip()), "")
    if not primera_linea:
        raise EntradaInvalida("El archivo está vacío. Descarga el CSV de ejemplo para ver el formato.")
    separador = ";" if primera_linea.count(";") > primera_linea.count(",") else ","
    flujo.seek(0)
    try:
        filas = [fila for fila in csv.reader(flujo, delimiter=separador, strict=True)
                 if fila and any(celda.strip() for celda in fila)]
    except csv.Error as error:
        raise EntradaInvalida("El CSV tiene un problema de formato. Revisa los separadores y las comillas.") from error
    if not filas:
        raise EntradaInvalida("El archivo está vacío. Descarga el CSV de ejemplo para ver el formato.")
    nombres = [columna.strip() for columna in filas[0]]
    if len(set(nombres)) != len(nombres):
        raise EntradaInvalida("Hay nombres de columna repetidos. Conserva una sola columna por nombre.")
    faltantes = [columna for columna in COLUMNAS_CSV if columna not in nombres]
    if faltantes:
        raise EntradaInvalida("Faltan estas columnas: " + ", ".join(faltantes) + ".")
    if len(filas) == 1:
        raise EntradaInvalida("El archivo contiene encabezados, pero no tiene filas de clientes.")
    for numero, fila in enumerate(filas[1:], start=2):
        if len(fila) != len(nombres):
            raise EntradaInvalida(f"La fila de datos {numero - 1} tiene una cantidad de columnas distinta del encabezado.")
    tabla = pd.DataFrame(filas[1:], columns=nombres)
    return validar_lote(tabla, separador)


def validar_lote(tabla, separador):
    elegidas = [*COLUMNAS_CSV]
    if "fecha_corte" in tabla.columns:
        elegidas.insert(1, "fecha_corte")
    lote = tabla[elegidas].copy()
    texto_id = lote["id_cliente"].str.strip()
    validos = texto_id.map(
        lambda id_: bool(re.fullmatch(r"[0-9]{1,19}", id_))
        and 1 <= int(id_) <= np.iinfo(np.int64).max
    )
    if not validos.all():
        raise EntradaInvalida("id_cliente debe ser un entero positivo. Filas: " + filas_con_error(~validos) + ".")
    lote["id_cliente"] = texto_id.map(int).astype("int64")
    duplicados = lote["id_cliente"].duplicated(keep=False)
    if duplicados.any():
        raise EntradaInvalida("Cada cliente debe aparecer una vez por lote. IDs repetidos en filas: "
                             + filas_con_error(duplicados) + ".")

    if "fecha_corte" in lote:
        fechas = lote["fecha_corte"].str.strip()
        fechas_validas = fechas.str.fullmatch(r"\d{4}-\d{2}-\d{2}") & pd.to_datetime(
            fechas, format="%Y-%m-%d", errors="coerce"
        ).notna()
        if not fechas_validas.all():
            raise EntradaInvalida("Usa una fecha válida en formato AAAA-MM-DD en fecha_corte. Filas: "
                                 + filas_con_error(~fechas_validas) + ".")
        if fechas.nunique() != 1:
            raise EntradaInvalida("El CSV contiene más de una fecha de corte. Carga un archivo por corte mensual.")
        lote["fecha_corte"] = fechas

    problemas = []
    for campo in CARACTERISTICAS:
        texto = lote[campo].str.strip()
        if separador == ";":
            texto = texto.str.replace(",", ".", regex=False)
        datos = pd.to_numeric(texto, errors="coerce")
        validos = np.isfinite(datos)
        if campo == "recencia_dias":
            validos &= datos.between(1, 90) & datos.mod(1).eq(0)
            regla = "entero de 1 a 90"
        elif campo == "frecuencia_facturas_90d":
            validos &= datos.ge(1) & datos.mod(1).eq(0)
            regla = "entero de al menos 1"
        else:
            validos &= datos.ge(0)
            regla = "importe numérico mayor o igual a 0"
        if not validos.all():
            problemas.append(f"{campo}: {regla}. Filas: {filas_con_error(~validos)}.")
        lote[campo] = datos
    if problemas:
        raise EntradaInvalida("Corrige estos valores del CSV (el encabezado cuenta como fila 1):\n\n"
                             + "\n\n".join(problemas))
    return lote


def puntuar(pipeline, clientes):
    probs = pipeline.predict_proba(clientes[CARACTERISTICAS])
    return probs[:, list(pipeline.classes_).index(1)]


def priorizar(pipeline, lote, cupo):
    puntuados = lote.assign(**{PROBABILIDAD: puntuar(pipeline, lote)})
    # Se ordena con la probabilidad completa, antes de redondear en pantalla.
    top = (puntuados.sort_values([PROBABILIDAD, "id_cliente"], ascending=[False, True])
           .head(cupo).reset_index(drop=True))
    # En empate exacto de probabilidades, el Random Forest elige la clase 0.
    top[OBJETIVO] = top[PROBABILIDAD].gt(.5).astype(int)
    top.insert(0, "prioridad", np.arange(1, len(top) + 1))
    return top


def consulta_individual(pipeline):
    st.subheader("Consulta individual")
    st.write("Ingresa la actividad del cliente en los 90 días previos al corte.")
    with st.form("consulta"):
        izquierda, derecha = st.columns(2)
        with izquierda:
            recencia = st.number_input("Días desde su última compra", min_value=1, max_value=90,
                                       value=20, step=1)
            frecuencia = st.number_input("Número de compras", min_value=1, value=3, step=1)
        with derecha:
            gasto = st.number_input("Gasto total (GBP)", min_value=0.0, value=120.0,
                                    step=1.0, format="%.2f")
            ticket = st.number_input("Ticket promedio (GBP)", min_value=0.0, value=40.0,
                                     step=1.0, format="%.2f")
        consultar = st.form_submit_button("Consultar riesgo", type="primary")
    if consultar:
        cliente = pd.DataFrame([[recencia, frecuencia, gasto, ticket]], columns=CARACTERISTICAS)
        try:
            prob = float(puntuar(pipeline, cliente)[0])
        except (ValueError, OverflowError, TypeError):
            st.error("No se pudo calcular el riesgo. Revisa que los valores ingresados sean válidos.")
            return
        with st.container(border=True):
            st.metric("Probabilidad de no volver a comprar en 60 días", f"{prob:.1%}")
            riesgo = "Riesgo alto" if prob > .5 else "Riesgo bajo"
            st.write(f"**{riesgo} de no recompra**")
            st.caption("El riesgo se considera alto por encima del 50 %. En lote se ordena por la probabilidad completa.")


def priorizacion_lote(pipeline):
    st.subheader("Priorización por lote")
    st.write("Carga los clientes elegibles de un solo corte mensual y elige cuántos puedes contactar.")
    with st.expander("Formato del CSV"):
        st.code(", ".join(COLUMNAS_CSV), language=None)
        st.write("Usa un ID único por cliente. Si incluyes fecha_corte, debe ser la misma en todas las filas.")
        st.caption("Importes en GBP. Usa punto decimal con CSV separado por comas. "
                   "Si tu CSV usa punto y coma, también puedes usar coma decimal.")
        st.download_button("Descargar CSV de ejemplo", DEMO_CSV, "Ejemplo_clientes_Online_Retail_II.csv",
                           mime="text/csv")
    archivo = st.file_uploader("Archivo de clientes (.csv)", type=["csv"])
    cupo = st.number_input("Cupo de contactos", min_value=1, value=CUPO_INICIAL, step=1)
    if archivo is None:
        return

    try:
        lote = leer_csv(archivo.getvalue())
        seleccion = priorizar(pipeline, lote, int(cupo))
    except EntradaInvalida as error:
        st.error(str(error))
        return
    except (ValueError, OverflowError, UnicodeError, TypeError):
        st.error("No se pudo procesar el CSV. Revisa los datos o prueba primero con el ejemplo.")
        return

    total, disponibles = st.columns(2)
    total.metric("Clientes en el archivo", f"{len(lote):,}")
    disponibles.metric("Clientes priorizados", f"{len(seleccion):,}")
    if len(lote) < cupo:
        st.info("El lote tiene menos clientes que el cupo. Se incluyeron todos los clientes válidos.")

    if "fecha_corte" in lote:
        st.caption(f"Fecha de corte: {lote['fecha_corte'].iloc[0]}")
    else:
        st.caption("El archivo se trató como un solo corte mensual.")
    vista = seleccion[["prioridad", "id_cliente", PROBABILIDAD]].copy()
    vista[PROBABILIDAD] = vista[PROBABILIDAD].map(lambda valor: f"{valor:.1%}")
    vista.columns = ["Prioridad", "ID del cliente", "Probabilidad de no recompra"]
    st.dataframe(vista, hide_index=True, width="stretch")
    st.download_button(
        "Descargar lista priorizada",
        data=seleccion.to_csv(index=False).encode("utf-8-sig"),
        file_name="Lista_priorizada_Online_Retail_II.csv",
        mime="text/csv",
        type="primary",
    )


def mostrar_app():
    st.set_page_config(page_title="Priorización comercial | Online Retail II", layout="centered")
    st.title("Priorización comercial")
    st.markdown("Identifica a los clientes con mayor probabilidad de pasar 60 días sin volver a comprar.")
    with st.sidebar:
        st.header("Sobre la herramienta")
        st.write("La Etapa 2 preparó el historial de Online Retail II. La Etapa 3 entrenó y evaluó "
                 "el modelo Random Forest. La Etapa 4 comparó la priorización con la regla de contactar "
                 "primero a los clientes que llevan más días sin comprar.")
        st.caption("Las estimaciones se basan en el historial. Su evaluación midió detección de no recompra.")

    try:
        pipeline = cargar_modelo()
    except EntradaInvalida as error:
        st.error(str(error))
        return
    except Exception:
        # Los errores técnicos de carga quedan fuera de la pantalla comercial.
        st.error("No se pudo abrir el modelo. Verifica el archivo y las dependencias de la app.")
        return

    individual, lote = st.tabs(["Consulta individual", "Priorización por lote"])
    with individual:
        consulta_individual(pipeline)
    with lote:
        priorizacion_lote(pipeline)


if __name__ == "__main__":
    mostrar_app()
