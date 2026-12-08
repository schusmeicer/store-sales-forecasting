# Previsão de Vendas em Supermercado — Store Sales (Kaggle)

Primeira competição no Kaggle: prever as vendas diárias de uma rede de supermercados equatoriana
([Store Sales – Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)).

**Resultado da primeira submission (07/12/2026): RMSLE 0,459 — posição #801 de 1.062 times no leaderboard.**

## O que foi feito

- **Feature engineering temporal sem vazamento de dados:** lags de vendas de 16, 21 e 28 dias
  (16 dias é o horizonte mínimo do `test.csv`) e médias móveis de 7 e 28 dias calculadas com
  `shift(16)`, por loja e por família de produto.
- **Enriquecimento da base:** junção com dados de lojas, transações diárias, preço do petróleo
  (`dcoilwtico`, com forward/backward fill) e feriados/eventos no Equador (função `add_holidays`,
  separando feriados locais, regionais e nacionais e tratando os transferidos).
- **Alvo:** `log1p(sales)`, com a predição final revertida com `expm1` e clipada em zero.
- **Validação honesta:** `TimeSeriesSplit` com 2 folds e janela de validação de 16 dias × 1.782 séries,
  respeitando a ordem temporal — nada de split aleatório em série temporal.
- **Modelo:** rede neural MLP em TensorFlow/Keras — `Dense(128) → BatchNorm → Dropout(0.2) →
  Dense(64) → BatchNorm → Dropout(0.2) → Dense(32) → BatchNorm → Dropout(0.2) → Dense(1)`,
  otimizador Adam, loss MSE, early stopping (patience 5, até 30 épocas, batch 1024).
- **Pré-processamento:** `ColumnTransformer` com `StandardScaler` nas numéricas e `OneHotEncoder`
  nas categóricas, ajustado só no treino de cada fold.

## Arquivos

| Arquivo | Descrição |
|---|---|
| `store-sales-time-series-forecasting.ipynb` | Notebook completo (versão 2, a que gerou a submission) |
| `README.md` | Este arquivo |

Os dados da competição **não** estão no repositório (são do Kaggle). Para reproduzir, baixe os CSVs na
[página da competição](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data)
e rode o notebook no Kaggle ou localmente com os arquivos em `data/` (ignorado pelo `.gitignore`).

## Links

- Notebook no Kaggle: https://www.kaggle.com/code/schusmeicer/store-sales-time-series-forecasting
- Competição: https://www.kaggle.com/competitions/store-sales-time-series-forecasting
- Post no LinkedIn sobre a primeira competição: https://www.linkedin.com/feed/update/urn:li:share:7535893268602150912/

## Próximos passos

- Testar gradient boosting (LightGBM/XGBoost) e comparar com a rede neural
- Mais features de calendário (dia da semana, mês, feriados) e de promoções (`onpromotion`)
- Tuning de hiperparâmetros e ensemble
