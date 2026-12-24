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
st.caption("Simule o valor das casas em 58 condados com dados do censo de 1990.")

if not DADOS_APP.is_file() or not MODELO_FINAL.is_file():
    st.error("Os dados ou o modelo do aplicativo estão ausentes. Gere os arquivos com os notebooks e o script preparar_dados_app.py.")
    st.stop()

condados = carregar_condados()

aba_previsao, aba_sobre = st.tabs(["Previsão", "Sobre os dados"])

with aba_previsao:
    coluna_entrada, coluna_mapa = st.columns([1, 1], gap="large")

    with coluna_entrada:
        st.subheader("Dados para previsão")
        nome = st.selectbox("Condado", condados["name"].tolist())
        condado = condados.loc[condados["name"] == nome].iloc[0]

        renda = st.slider(
            "Renda típica das famílias (US$)",
            min_value=5_000,
            max_value=106_000,
            value=int(round(float(condado["median_income"]) * 10_000)),
            step=100,
            key=f"renda_{nome}",
        )
        idade = st.slider(
            "Idade típica das casas (anos)",
            min_value=1.0,
            max_value=51.0,
            value=float(condado["housing_median_age"]),
            step=0.5,
            key=f"idade_{nome}",
        )
        with st.expander("Como funciona a previsão?"):
            st.write(
                "Escolha um condado para ver a renda das famílias e a idade das casas "
                "usadas como ponto de partida. Experimente aumentar a idade das casas "
                "e clicar em **Fazer previsão**. Com os dados de 1990, o aplicativo "
                "estima quanto as casas costumavam valer nesse cenário. A localização "
                "e a população continuam sendo as do condado escolhido."
            )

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
        st.metric("Valor típico estimado das casas", f"US$ {valor}")
        st.caption("Estimativa para a região, não para um imóvel específico.")

    st.caption("A estimativa retrata os preços de 1990 e serve para comparar regiões.")

with aba_sobre:
    st.subheader("O que o aplicativo estima?")
    st.markdown("""
    Usamos [dados da Califórnia](https://www.kaggle.com/datasets/camnugent/california-housing-prices/data)
    do censo de 1990 para estimar o **valor típico das casas de uma região**:
    metade das casas tem preço menor e metade tem preço maior.

    Cada registro reúne informações de uma pequena área, como a renda dos
    moradores, a idade das casas e a proximidade do litoral.
    """)

    originais, tratadas, regioes = st.columns(3)
    originais.metric("Registros iniciais", "20.640")
    tratadas.metric("Registros usados no treino", "17.564")
    regioes.metric("Condados no mapa", len(condados))

    st.divider()
    st.subheader("Como preparamos os dados?")
    st.markdown("""
    Retiramos registros incompletos, valores extremos e dois casos de ilhas
    com poucos exemplos para comparação. Depois, calculamos medidas como o
    número médio de cômodos e de moradores por domicílio.

    Usamos a localização de cada área para identificar seu condado. Assim,
    ao escolher um condado na lista, você começa com valores típicos daquela
    região e pode ajustar a renda e a idade das casas para simular outros cenários.
    """)

    st.divider()
    st.subheader("Qual modelo chegou mais perto dos valores reais?")
    st.markdown("""
    Dividimos os dados em cinco partes. A cada rodada, os modelos aprenderam
    com quatro partes e fizeram previsões para a quinta. Repetimos o processo
    até testar todas as partes.

    O **Ridge polinomial** teve o menor erro médio. A tabela mostra quanto
    as estimativas se afastaram dos valores registrados, em média, para
    mais ou para menos. Quanto menor o erro, melhor.
    """)

    comparacao = pd.DataFrame(
        [
            ("DummyRegressor", "US$ 76.702"),
            ("Regressão linear", "US$ 40.780"),
            ("Regressão linear com transformação", "US$ 38.680"),
            ("Regressão polinomial", "US$ 35.588"),
            ("Elastic Net polinomial", "US$ 36.012"),
            ("Ridge polinomial", "US$ 35.367"),
        ],
        columns=["Modelo", "Erro médio absoluto"],
    )
    st.dataframe(comparacao, hide_index=True, use_container_width=True)

    with st.expander("Como treinamos o Ridge?"):
        st.markdown("""
        Testamos **33 combinações** com o **GridSearchCV**, dando mais peso
        aos erros grandes. A melhor combinação usou **grau 3** e **alpha 20**.

        - **OrdinalEncoder** e **OneHotEncoder** converteram as faixas de renda
          e a proximidade do oceano em números.
        - **RobustScaler** colocou os dados em escalas comparáveis.
        - **PolynomialFeatures** combinou características para captar relações
          como a influência conjunta da renda e da idade das casas.
        - **Ridge** limitou a influência de cada característica para ajudar
          o modelo a fazer previsões em áreas que ainda não tinha visto.
        - **QuantileTransformer** mudou a escala dos preços durante o treino.
          Na previsão, o modelo converte o resultado de volta para dólares.
        """)

    st.info(
        "A simulação usa dados de 1990 e resume características de uma região. "
        "Para avaliar uma casa hoje, seria preciso considerar o imóvel e os preços atuais."
    )
