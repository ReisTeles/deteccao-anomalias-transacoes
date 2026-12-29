# deteccao-anomalias-transacoes
# Detecção de Anomalias em Transações com Python

Projeto desenvolvido para o desafio da DIO com foco em detecção de fraudes em cartões de crédito utilizando Machine Learning, lidando com desbalanceamento extremo de classes.

## 1. O Problema e o Desbalanceamento
O dataset (`creditcard.csv`, carregado diretamente via URL para respeitar o limite do GitHub) possui **284.807 transações**, das quais:
- **Classe 0 (Normal):** 99,827%
- **Classe 1 (Fraude):** 0,173% (394 no treino e 98 no teste)

Por causa desse desbalanceamento, a acurácia é enganosa. As métricas principais avaliadas na **classe 1 (Fraude)** foram **Recall**, **Precisão**, **F1-Score** e **PR-AUC**.

## 2. Preparação dos Dados e Engenharia de Atributos
- Transformação logarítmica (`np.log1p`) na coluna `Amount` para reduzir assimetria.
- Criação de variáveis temporais (`Hour` e `Time_diff`) para capturar comportamento sequencial ao longo do tempo.
- Divisão estratificada (`train_test_split` com `stratify=y`, 80% treino / 20% teste).
- Uso de `Pipeline` do Scikit-Learn com `StandardScaler` ajustado apenas no treino, evitando *data leakage*.

## 3. Comparação de Modelos (Classe 1 - Fraude)

| Modelo | Limiar | Recall | Precisão | F1-Score | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.5 | 0.8980 | 0.0535 | 0.1009 | 0.7125 |
| Logistic Regression | 0.3 | 0.9184 | 0.0255 | 0.0495 | 0.7125 |
| **Random Forest** | **0.5** | **0.7959** | **0.9630** | **0.8715** | **0.8634** |
| **Random Forest** | **0.3** | **0.8265** | **0.9205** | **0.8710** | **0.8634** |
| XGBoost | 0.5 | 0.8571 | 0.3294 | 0.4759 | 0.7819 |
| XGBoost | 0.3 | 0.8878 | 0.1812 | 0.3010 | 0.7819 |

## 4. Ajuste de Limiar e Explicabilidade (SHAP)
- Reduzir o limiar de `0.5` para `0.3` aumentou o **Recall** em todos os modelos, com o *trade-off* de reduzir a precisão. No **Random Forest**, o Recall subiu de 0.7959 para 0.8265 mantendo 0.9205 de precisão.
- A análise com **SHAP** (`TreeExplainer`) no XGBoost foi aplicada em uma amostra do conjunto de teste para auditar o impacto das variáveis.

## 5. Evoluções em Relação ao Roteiro Base
1. **Pipeline completo** (`StandardScaler` + classificador) para os modelos, incluindo o Random Forest, evitando vazamento de dados.
2. **Variáveis de comportamento ao longo do tempo** (`Hour` e `Time_diff`) a partir de `Time`.
