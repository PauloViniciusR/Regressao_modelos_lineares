"""Gera a base compacta utilizada pelo aplicativo Streamlit."""

import geopandas as gpd
from joblib import load

from notebooks.src.config import DADOS_APP, DADOS_GEO_MEDIAN, MODELO_FINAL


def preparar_dados_app():
    modelo = load(MODELO_FINAL)
    colunas = ["name", *modelo.feature_names_in_, "geometry"]
    condados = gpd.read_parquet(DADOS_GEO_MEDIAN)[colunas].copy()
    condados["geometry"] = condados.geometry.simplify(0.002, preserve_topology=True)

    DADOS_APP.parent.mkdir(parents=True, exist_ok=True)
    condados.to_parquet(DADOS_APP, index=False)
    print(f"Base do app salva com {len(condados)} condados: {DADOS_APP}")


if __name__ == "__main__":
    preparar_dados_app()
