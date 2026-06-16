# House Prices — Advanced Regression Techniques

Projeto de Machine Learning e Análise de Dados aplicado ao conjunto de dados [House Prices](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) do Kaggle. O objetivo é explorar, modelar e prever o preço de venda de residências em Ames, Iowa (EUA), utilizando técnicas de aprendizagem supervisionada e não supervisionada.

---

## Sumário

- [Visao Geral](#visao-geral)
- [Dataset](#dataset)
- [Tecnologias Utilizadas](#tecnologias-utilizadas)
- [Estrutura do Projeto](#estrutura-do-projeto)
- [Metodologia](#metodologia)
- [Resultados](#resultados)
- [Como Executar](#como-executar)
- [Licenca](#licenca)

---

## Visão Geral

Este projeto percorre o pipeline completo de um projeto de ciência de dados:

1. **Analise Exploratoria de Dados (EDA)** — distribuicoes, correlacoes, tendencias temporais e impacto de variaveis categoricas.
2. **Feature Engineering** — tratamento de valores ausentes, criacao de variaveis derivadas, codificacao e selecao de features.
3. **Aprendizagem Supervisionada** — modelos de regressao (Linear e Gradient Boosting) e classificacao (Regressao Logistica e Random Forest).
4. **Aprendizagem Nao Supervisionada** — clusterizacao (K-Means), reducao de dimensionalidade (PCA), mineracao de regras de associacao (Apriori) e deteccao de anomalias (LOF).
5. **Avaliacao e Comparacao** — metricas quantitativas e visualizacoes comparativas.

---

## Dataset

| Atributo | Valor |
|---|---|
| Fonte | [Kaggle — House Prices](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) |
| Arquivo | `train.csv` |
| Observacoes | 1.460 |
| Variaveis originais | 81 (80 features + variavel alvo) |
| Variaveis numericas | 38 |
| Variaveis categoricas | 43 |
| Variavel alvo | `SalePrice` (preco de venda em dolares) |
| Mediana do preco | $163.000 |

O dataset descreve 79 caracteristicas de residencias, incluindo area construida, qualidade geral, ano de construcao, numero de comodos, tipo de garagem, material de revestimento, entre outras.

---

## Tecnologias Utilizadas

| Categoria | Biblioteca | Versao Minima |
|---|---|---|
| Manipulacao de dados | `pandas`, `numpy` | 1.5+ |
| Visualizacao | `matplotlib`, `seaborn` | 3.5+ / 0.12+ |
| Machine Learning | `scikit-learn` | 1.2+ |
| Regras de associacao | `mlxtend` | 0.22+ |
| Ambiente | Jupyter Notebook | 6.0+ |

---

## Estrutura do Projeto

```
analise-dados/
├── train.csv                      # Dataset original (Kaggle)
├── notebook_house_prices.ipynb    # Notebook principal com toda a analise
└── README.md                      # Este arquivo
```

---

## Metodologia

### Analise Exploratoria de Dados

- Distribuicao de `SalePrice` (histograma, boxplot, transformacao logaritmica).
- Matriz de correlacao (heatmap) das 15 variaveis mais correlacionadas com o preco.
- Scatter plots com linhas de tendencia para os principais preditores.
- Boxplots segmentados por qualidade geral, bairro e qualidade exterior.
- Analise temporal: preco mediano por ano de construcao e relacao idade vs preco.

### Feature Engineering

- Remocao de colunas com mais de 60% de valores ausentes (`PoolQC`, `MiscFeature`, `Alley`, `Fence`).
- Imputacao: mediana para variaveis numericas, moda para categoricas.
- Criacao de 6 variaveis derivadas:
  - `TotalSF` — area total construida (porrao + 1o andar + 2o andar).
  - `TotalBath` — total de banheiros (completos + meio banheiro ponderado).
  - `TotalPorchSF` — area total de varandas.
  - `HasGarage`, `HasBsmt`, `HasFireplace` — indicadores binarios de presenca.
- One-Hot Encoding com `drop_first=True`.
- Selecao de features por correlacao absoluta > 0.05 com o alvo, resultando em **153 features**.

### Aprendizagem Supervisionada

**Regressao** — previsao direta do `SalePrice`:
- Regressao Linear Multipla
- Gradient Boosting Regressor (300 estimadores, max_depth=4, learning_rate=0.1)

**Classificacao** — previsao da variavel binaria `Is_Expensive` (preco acima da mediana):
- Regressao Logistica
- Random Forest Classifier (200 estimadores, max_depth=10)

Divisao dos dados: 80% treino / 20% teste. Padronizacao com `StandardScaler`.

### Aprendizagem Nao Supervisionada

- **K-Means**: selecao automatica de k pelo metodo do cotovelo e Silhouette Score.
- **PCA**: reducao para 2 e 3 componentes com visualizacao dos clusters e analise de variancia acumulada.
- **Apriori (mlxtend)**: discretizacao de 7 variaveis em indicadores binarios e extracao de regras com suporte minimo de 15% e confianca minima de 70%.
- **Local Outlier Factor (LOF)**: deteccao de anomalias com n_neighbors=20 e contamination=5%.

---

## Resultados

### Modelos de Regressao

| Modelo | R2 | MAE | RMSE |
|---|---|---|---|
| Regressao Linear | 0.8824 | $18.917,94 | $30.030,51 |
| Gradient Boosting | **0.9065** | **$16.012,32** | **$26.779,17** |

O Gradient Boosting superou a Regressao Linear em todas as metricas, capturando relacoes nao-lineares entre as variaveis.

### Modelos de Classificacao

| Modelo | Acuracia | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Regressao Logistica | 0.9281 | 0.8819 | 0.9695 | 0.9236 |
| Random Forest | **0.9486** | **0.9328** | **0.9542** | **0.9434** |

O Random Forest obteve o melhor desempenho geral, com destaque para a alta precisao (93.28%) que minimiza falsos positivos.

### Clusterizacao

| Metrica | Valor |
|---|---|
| Numero otimo de clusters (k) | 2 |
| Silhouette Score | 0.0857 |

O Silhouette Score relativamente baixo indica que os grupos se sobrepoe parcialmente, o que e esperado em dados imobiliarios com alta variabilidade.

### Deteccao de Anomalias

| Metrica | Valor |
|---|---|
| Inliers | 1.109 (94.9%) |
| Outliers | 59 (5.1%) |

O LOF identificou 59 residencias com combinacoes atipicas de caracteristicas e preco, uteis para auditoria de dados ou identificacao de oportunidades de mercado.

---

## Como Executar

### Pre-requisitos

- Python 3.8 ou superior
- pip (gerenciador de pacotes)

### Instalacao

```bash
git clone https://github.com/leofevife/House-Prices-Advanced-Regression-Techniques.git
cd House-Prices-Advanced-Regression-Techniques
pip install pandas numpy matplotlib seaborn scikit-learn mlxtend jupyter
```

### Execucao

```bash
jupyter notebook notebook_house_prices.ipynb
```

Execute todas as celulas sequencialmente. O notebook carrega os dados a partir do arquivo `train.csv` que deve estar no mesmo diretorio.

---

## Licenca

Este projeto e destinado a fins educacionais e academicos. O dataset original pertence ao Kaggle e seus respectivos autores.
