# Hackathon Forecast - Previsão de Reposição de Produtos

Projeto desenvolvido para o Hackathon Forecast da Big Data, focado na previsão de demanda para reposição de produtos no varejo.

## Estrutura do Projeto

- `data/`: Dados pré-processados e brutos
- `notebooks/`: Análises exploratórias e experimentos
- `src/`: Código fonte modular
  - `preprocess.py`: Pré-processamento e feature engineering
  - `model_pytorch.py`: Modelos implementados em PyTorch
  - `model_tensorflow.py`: Modelos implementados em TensorFlow/Keras
  - `evaluate.py`: Métricas e avaliação de modelos
- `docs/`: Relatórios e documentação

## Métricas de Avaliação

- WMAPE (Weighted Mean Absolute Percentage Error)
- RMSE (Root Mean Square Error)
- MAE (Mean Absolute Error)

## Como Executar

1. Instale as dependências: `pip install -r requirements.txt`
2. Pré-processe os dados: `python src/preprocess.py`
3. Treine os modelos: `python src/model_tensorflow.py` ou `python src/model_pytorch.py`
4. Avalie os resultados: `python src/evaluate.py`
