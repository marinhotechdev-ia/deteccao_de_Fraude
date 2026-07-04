# Detecção de Fraude em Transações de Varejo

Este projeto implementa um pipeline completo e modular de Machine Learning voltado para a detecção de fraudes em transações de varejo e e-commerce. A solução lida nativamente com dados altamente desbalanceados (~100 mil registros), combinando pré-processamento justificado, modelos supervisionados robustos e abordagens não supervisionadas de detecção de anomalias.

## Estrutura do Repositório

- `pipeline.py`: Script unificado contendo as etapas de:
  - Análise Exploratória de Dados (EDA) essencial (info, missing values, correlação).
  - Pré-processamento com pipelines do scikit-learn (Imputação, Encoders, Scalers).
  - Treinamento supervisionado (Random Forest, XGBoost, LightGBM).
  - Detecção de anomalias (Isolation Forest).
  - Avaliação comparativa de todos os modelos.
- `retail_fraud_detection_100k.csv`: Dataset contendo o histórico de transações (necessário incluir no diretório).
- `README.md`: Documentação e instruções do projeto.

## Pré-requisitos

É necessário possuir o Python 3.8+ e as seguintes bibliotecas instaladas no ambiente:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm tabulate
```

## Instruções de Execução

1. Clone o repositório ou baixe os arquivos para sua máquina local.
2. Certifique-se de que a base de dados `retail_fraud_detection_100k.csv` encontra-se na mesma pasta que os scripts.
3. Execute o pipeline de avaliação via terminal:

```bash
python pipeline.py
```

Durante a execução, o terminal imprimirá os logs de EDA, a matriz de correlação, um placar comparativo dos modelos (F1-Score, ROC-AUC, Precision, Recall) e uma conclusão, finalizando com a renderização visual da Matriz de Confusão do modelo vencedor.
