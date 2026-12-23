import sys
from pathlib import Path

import folium
import geopandas as gpd
import pandas as pd
import streamlit as st

from joblib import load
from streamlit.components.v1 import html
from threadpoolctl import threadpool_limits

# Permite iniciar o app a partir de qualquer pasta do projeto.
PASTA_APP = Path(__file__).resolve().parent
if str(PASTA_APP) not in sys.path:
    sys.path.insert(0, str(PASTA_APP))

from notebooks.src.config import DADOS_APP, MODELO_FINAL


@st.cache_data
def carregar_condados():
    return gpd.read_parquet(DADOS_APP).sort_values("name")


@st.cache_resource
def carregar_modelo():
    return load(MODELO_FINAL)


def preparar_entrada(condado, modelo, renda, idade):
    """Monta as mesmas variáveis utilizadas no treinamento do Ridge."""
    entrada = condado[modelo.feature_names_in_.tolist()].to_frame().T
    entrada["median_income"] = renda / 10_000
    entrada["housing_median_age"] = idade

    # Repete as transformações de engenharia de atributos do notebook de EDA.
    entrada["median_income_cat"] = pd.cut(
        entrada["median_income"],
        bins=[0, 1.5, 3, 4.5, 6, float("inf")],
        labels=[1, 2, 3, 4, 5],
    ).astype(int)

    for coluna in modelo.feature_names_in_:
        if coluna != "ocean_proximity":
            entrada[coluna] = pd.to_numeric(entrada[coluna])

    entrada["rooms_per_household"] = entrada["total_rooms"] / entrada["households"]
    entrada["population_per_household"] = entrada["population"] / entrada["households"]
    entrada["bedrooms_per_room"] = entrada["total_bedrooms"] / entrada["total_rooms"]
    return entrada


def criar_mapa(condados, nome):
    selecionado = condados.loc[condados["name"] == nome, ["name", "geometry"]].copy()
    xmin, ymin, xmax, ymax = selecionado.total_bounds

    # As geometrias da base do aplicativo já estão simplificadas.
    mapa = folium.Map(tiles="OpenStreetMap", control_scale=True)
    folium.GeoJson(
        selecionado,
        tooltip=folium.GeoJsonTooltip(fields=["name"], aliases=["Condado"]),
        style_function=lambda _: {"color": "#2563eb", "weight": 2, "fillOpacity": 0.25},
    ).add_to(mapa)
    mapa.fit_bounds([[ymin, xmin], [ymax, xmax]], padding=(20, 20))
    return mapa


st.set_page_config(page_title="Previsão de imóveis na Califórnia", layout="wide")
st.title("Previsão de imóveis na Califórnia")
st.caption("Projeto de regressão com Ridge e variáveis polinomiais")

if not DADOS_APP.is_file() or not MODELO_FINAL.is_file():
    st.error("Os dados ou o modelo do aplicativo estão ausentes. Gere os arquivos com os notebooks e o script preparar_dados_app.py.")
    st.stop()

condados = carregar_condados()

coluna_entrada, coluna_mapa = st.columns([1, 1], gap="large")

with coluna_entrada:
    st.subheader("Dados para previsão")
    nome = st.selectbox("Condado", condados["name"].tolist())
    condado = condados.loc[condados["name"] == nome].iloc[0]

    renda = st.slider(
        "Renda mediana (US$)",
        min_value=5_000,
        max_value=106_000,
        value=int(round(float(condado["median_income"]) * 10_000)),
        step=100,
        key=f"renda_{nome}",
    )
    idade = st.slider(
        "Idade mediana das casas (anos)",
        min_value=1.0,
        max_value=51.0,
        value=float(condado["housing_median_age"]),
        step=0.5,
        key=f"idade_{nome}",
    )
    st.caption("As demais variáveis usam os valores de referência do condado selecionado.")

with coluna_mapa:
    st.subheader("Localização do condado")
    mapa = criar_mapa(condados, nome)
    html(mapa.get_root().render(), height=400)

if st.button("Fazer previsão", type="primary"):
    modelo = carregar_modelo()
    entrada = preparar_entrada(condado, modelo, renda, idade)
    with threadpool_limits(limits=2):
        previsao = float(modelo.predict(entrada)[0])
    valor = f"{previsao:,.2f}".replace(",", "_").replace(".", ",").replace("_", ".")
    st.metric("Valor mediano estimado das casas", f"US$ {valor}")

st.caption("Base histórica do censo de 1990, com observações por grupo de blocos censitários.")
