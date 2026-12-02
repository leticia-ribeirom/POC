# 3. Surrogate — variante B: NSGA-II + Random Forest

Esta pasta contém a **variante B** do projeto: o NSGA-II da variante A com um modelo substituto
(*surrogate*), um Random Forest (BREIMAN, 2001), que filtra os candidatos antes da avaliação real.
Ela usa o benchmark de `../2. benchmark` e o NSGA-II de `../1. baseline`, sem mudar nada neles.

> **Resumo da Fase 3.** A variante B está implementada, testada e configurada (configuração final
> decidida em 09/11/2026, seção 7). Nas instâncias de
> ajuste, ela supera o NSGA-II puro nas três dimensões. A comparação completa A × B, com as 15
> instâncias e as curvas ECDF do COCO, está na Fase 4 (`../4. comparacao_ab`): B é melhor que A
> nas três dimensões também nas 15 instâncias.

**Conteúdo**

1. [Passo a passo para rodar](#1-passo-a-passo-para-rodar)
2. [Como a variante B funciona](#2-como-a-variante-b-funciona)
3. [Decisão 1: a regra de pré-seleção](#3-decisão-1-a-regra-de-pré-seleção)
4. [Decisão 2: o número de candidatos](#4-decisão-2-o-número-de-candidatos)
5. [Decisão 3: a amostra inicial](#5-decisão-3-a-amostra-inicial)
6. [Testes de sanidade](#6-testes-de-sanidade)
7. [Configuração final da variante B](#7-configuração-final-da-variante-b-decidida-em-09112026)
8. [Arquivos](#8-arquivos)
9. [Referências](#9-referências)

---

## 1. Passo a passo para rodar

Mesmo ambiente das outras pastas (`pip install -r ../requirements.txt`). **Use o scikit-learn
1.8.0**: o Random Forest muda entre versões, e com outra versão os números da variante B mudam
(com a 1.9.1, a demonstração da Fase 3 deu 0,159 em vez de 0,225). A variante A não depende dele.

```bash
cd "3. surrogate"
```

| Comando | Tempo (2 núcleos) | O que faz |
|---|---|---|
| `python nsga2_surrogate.py` | ~2 s | Demonstração: uma execução (f1, D = 10), geração a geração |
| `python testes_surrogate.py` | ~3 min | Testes S1 a S5 (seção 6) |
| `python experimento_preselecao.py` | ~25 min | Decisão 1: a regra de pré-seleção (seção 3) |
| `python experimento_candidatos.py` | ~1 h | Decisão 2: 100, 200 ou 500 candidatos (seção 4) |
| `python experimento_amostra_inicial_b.py` | ~40 min | Decisão 3: amostra inicial (seção 5); precisa do anterior |
| `python experimento_alvos.py` | ~50 min | Confirmação dos alvos do Random Forest (seção 7) |
| `python grafico_fase3.py` | segundos | Gráficos C1 e C2 |

Todos os experimentos aceitam `--so-analise`, que refaz só as tabelas a partir de `exdata/`.

---

## 2. Como a variante B funciona

A única diferença para a variante A está entre "gerar filhos" e "avaliar":

| Passo | Variante A | Variante B |
|---|---|---|
| Gerar | 20 filhos (torneio, SBX, mutação) | **100 candidatos**, do mesmo jeito (5 blocos de 20) |
| Treinar | — | Random Forest com **todas** as avaliações reais feitas até ali |
| Prever | — | os dois objetivos de cada candidato (não gasta orçamento) |
| Escolher | — | **pré-seleção**: os 20 mais promissores pelas previsões (seção 3) |
| Avaliar | os 20 filhos | só os 20 escolhidos |
| Sobreviver | `selNSGA2(pais + filhos)` | igual |

Todo o resto (amostra inicial, operadores, seeds, contador de orçamento, COCO) é o da variante A.
Por isso, com 20 candidatos (nada para filtrar), a variante B dá **exatamente** o mesmo resultado
que a A (teste S1).

**O Random Forest** (scikit-learn): 100 árvores, um modelo para os dois objetivos, objetivos
normalizados para [0, 1] pelo mínimo e máximo das avaliações já feitas, e retreinado a cada geração.
A **incerteza** de uma previsão é o desvio-padrão entre as previsões das 100 árvores: se elas
discordam muito, o modelo sabe pouco sobre aquela região.

**Por que o Random Forest é um bom surrogate aqui:** treina rápido com poucos dados, não exige
ajuste fino e dá uma medida de incerteza de graça (a discordância entre as árvores).

---

## 3. Decisão 1: a regra de pré-seleção

A pré-seleção decide **quais 20** dos 100 candidatos serão avaliados. A primeira versão escolhia
pelo valor **previsto**, com o mesmo critério do NSGA-II (frente de Pareto + crowding distance), e
ficou **pior** que a variante A. Para entender por quê, foi testado um "surrogate perfeito"
(oráculo), que prevê com a própria função: com ele, a variante B vence a A em quase todas as
execuções. Ou seja, **a ideia funciona; o problema era a regra de escolha.**

`experimento_preselecao.py`: D = 10, 55 funções, instâncias 1 e 2 (110 execuções por regra),
100 candidatos (`resultados/preselecao.txt`):

| Regra | Como escolhe | Mediana de delta_HV | Melhor que A em | Wilcoxon contra A |
|---|---|---|---|---|
| Variante A (referência) | — | 0.287 | — | — |
| `media` | pela previsão | 0.345 | 32% | **pior** (p = 2 × 10⁻⁷) |
| `mista` | metade pela previsão, metade sorteada | 0.301 | 44% | empate (p = 0,36) |
| `lcb`, k = 0,5 | previsão − 0,5 × incerteza | 0.256 | 65% | melhor (p = 0,001) |
| **`lcb`, k = 1** | **previsão − 1 × incerteza** | **0.238** | **66%** | **melhor (p = 0,001)** |
| `lcb`, k = 2 | previsão − 2 × incerteza | 0.271 | 51% | empate (p = 0,89) |
| `lcb`, k = 1, alvo em posto | igual, treinando com a ordem dos valores | 0.248 | 61% | melhor (p = 0,004) |
| oráculo (limite) | com a função real | 0.131 | 99% | melhor (p = 10⁻¹⁹) |

**Por que escolher só pela previsão falha.** O Random Forest só consegue prever valores parecidos
com os que já viu (ele não extrapola). Um candidato numa região nova e boa recebe uma previsão
"média", e o algoritmo acaba avaliando sempre perto do que já conhece: explora pouco e para de
melhorar.

**Por que o LCB funciona.** O critério *lower confidence bound* (LCB) subtrai a incerteza da
previsão: um candidato com previsão razoável, mas numa região onde o modelo sabe pouco, fica
"otimista" e tem chance de ser avaliado. É o equilíbrio entre **aproveitar** o que o modelo sabe e
**explorar** onde ele não sabe, comum na otimização com surrogate (JONES; SCHONLAU; WELCH, 1998).
Depois do LCB, os 20 são escolhidos por frente de Pareto + crowding distance, como no NSGA-II.

**Decisão: `lcb` com k = 1** ✅ (o melhor dos três pesos e o valor mais usado). Foi escolhida numa
sondagem em D = 10 com duas instâncias; nas seções 4 e 5, com as três dimensões e cinco
instâncias, a variante B com LCB vence a A em todas as dimensões, o que confirma a escolha.

---

## 4. Decisão 2: o número de candidatos

`experimento_candidatos.py`: 100, 200 e 500 candidatos (o Random Forest sempre escolhe 20), nas
55 funções × D = 5, 10, 20 × instâncias de ajuste 1 a 5 (275 execuções por dimensão), com as
mesmas seeds da variante A (`resultados/candidatos.txt`, gráfico **`resultados/C1_candidatos.png`**).
Mediana de delta_HV final:

| D | Orçamento | Variante A | B, 100 cand. | B, 200 cand. | B, 500 cand. |
|---|---|---|---|---|---|
| 5 | 150 | 0.252 | **0.187** | **0.185** | **0.187** |
| 10 | 300 | 0.274 | **0.229** | **0.227** | **0.224** |
| 20 | 600 | 0.284 | **0.267** | **0.261** | 0.276 |

**Contra a variante A** (Wilcoxon pareado): as três configurações são melhores nas três dimensões
(p < 10⁻⁵ em todos os casos), vencendo em 62% a 72% das execuções.

**Entre si** (Wilcoxon pareado contra 100 candidatos): **empatam em D = 10 e D = 20** (p entre 0,17
e 0,84). Em D = 5, 200 e 500 foram um pouco piores (p = 0,05 e p = 0,001).

**Decisão: 100 candidatos.** É o mais barato (menos previsões por geração) e empata ou ganha nas
três dimensões. Mais candidatos não ajudaram: com um modelo treinado com poucas centenas de
avaliações, escolher "o melhor de 25" não é mais confiável que escolher "o melhor de 5". ✅

---

## 5. Decisão 3: a amostra inicial

Na variante B, a amostra inicial é o **primeiro conjunto de treino** do Random Forest: com mais
exemplos, ele começa prevendo melhor, mas sobra menos orçamento para a evolução.
`experimento_amostra_inicial_b.py` compara 20, 40 e 11D − 1 (a regra do K-RVEA; CHUGH et al., 2018)
com 100 candidatos, nas instâncias 1 a 5 (`resultados/amostra_inicial_b.txt`, gráfico
**`resultados/C2_amostra_inicial_b.png`**). Mediana de delta_HV final:

| D | Orçamento | Variante A | B, amostra 20 | B, amostra 40 | B, amostra 11D − 1 |
|---|---|---|---|---|---|
| 5 | 150 | 0.252 | 0.187 | **0.175** | 0.188 (54) |
| 10 | 300 | 0.274 | 0.229 | **0.220** | 0.256 (109) |
| 20 | 600 | 0.284 | 0.267 | **0.258** | 0.272 (219) |

Wilcoxon pareado contra a amostra 20:

- **40 empata com 20 em D = 5 e D = 10** (p = 0,43 e 0,50) e **é melhor em D = 20** (p = 0,008,
  vence em 59% das execuções). A mediana com 40 é a menor nas três dimensões.
- **11D − 1 é pior que 20 nas três dimensões** (p < 0,005): gasta orçamento demais no sorteio.

**Decisão (09/11/2026): amostra inicial de 40 em todas as variantes.** ✅ Pelo protocolo, a amostra
inicial é **igual para todas as variantes**, então a variante A também passou para 40, coerente
com a Fase 2 (no NSGA-II puro, 40 também foi um pouco melhor que 20; `../1. baseline`, seção 5.2).
O baseline foi refeito com 40. Os experimentos das seções 3 a 5 foram feitos com 20 (a referência
da variante A neles é `../1. baseline/resultados/bbob_finais_ini20.csv`) e ficam como registro.

---

## 6. Testes de sanidade

`testes_surrogate.py` (`resultados/relatorio_testes_surrogate.txt`):

| Teste | O que confere | Resultado |
|---|---|---|
| **S1** sem filtro = A | com 20 candidatos, B faz exatamente as mesmas avaliações que A (f1, f20, f46; D = 10) | ✅ idênticas |
| **S2** orçamento | 150, 300 e 600 avaliações; o COCO conta o mesmo; as previsões não gastam orçamento | ✅ |
| **S3** reprodutibilidade | mesma seed → mesmo resultado | ✅ |
| **S4** surrogate perfeito | com um oráculo no lugar do Random Forest, B vence A nas 55 funções (D = 10) | ✅ mediana 0,139 × 0,274; 100% das funções |
| **S5** o modelo aprende | a ordem prevista para os escolhidos concorda com a real (tau de Kendall) | ✅ tau médio 0,63; positivo em 100% das gerações |

**Como ler o S4 e o S5 juntos.** O Random Forest acerta bem a **ordem** dos candidatos (tau 0,63;
1 seria perfeito), e um modelo perfeito levaria a mediana de 0,274 para 0,139. A variante B com o
Random Forest fica no meio do caminho (0,229 em D = 10, nas instâncias 1 a 5 da seção 4), então **ainda há
espaço para um surrogate melhor**, e foi aí que o LLM da variante C entrou, propondo
candidatos melhores para o filtro (`../5. llm`: C ficou melhor que B nas três dimensões).

---

## 7. Configuração final da variante B (decidida em 09/11/2026)

| Item | Valor | Status e justificativa |
|---|---|---|
| Modelo | Random Forest (scikit-learn 1.8.0), **100 árvores** | ✅ padrão da biblioteca, **não ajustado**: o modelo já funciona (tau de Kendall 0,63; B vence A), e ajustar detalhes do modelo custaria horas sem mudar a pergunta do trabalho |
| Retreino | **a cada geração**, com todas as avaliações reais | ✅ a opção mais simples e a mais atualizada; retreinar menos só economizaria tempo, que não é o gargalo |
| Alvos | objetivos normalizados para [0, 1] pelo arquivo (**min-max**) | ✅ confirmado abaixo: nenhuma das duas opções ganha sempre; mantido o min-max |
| Pré-seleção | LCB (previsão − 1 × incerteza) + frente de Pareto e crowding | ✅ seção 3 |
| Candidatos por geração | **100** | ✅ seção 4 |
| Amostra inicial | **40** (todas as variantes) | ✅ seção 5 |

**Confirmação dos alvos** (`experimento_alvos.py`, `resultados/alvos.txt`): min-max × posto na
configuração final (LCB, 100 candidatos, amostra 40), nas 55 funções × D = 5, 10, 20 × instâncias
1 a 5. Mediana de delta_HV final:

| D | min-max | posto | Wilcoxon pareado |
|---|---|---|---|
| 5 | 0.175 | **0.171** | posto melhor (vence em 64%; p = 5 × 10⁻⁶) |
| 10 | **0.220** | 0.231 | empate (p = 0,35) |
| 20 | **0.258** | 0.268 | min-max melhor (posto vence em só 41%; p = 0,001) |

Nenhuma das duas é melhor em todas as dimensões. O min-max foi mantido porque é melhor na
dimensão mais difícil (D = 20), empata em D = 10, é o mais simples de explicar e é o que todos os
experimentos de decisão já usaram. A sondagem da seção 3 (D = 10, duas instâncias) sugeria uma
vantagem do min-max também em D = 10, que não se confirmou com mais instâncias.

**Como relatar no artigo.** O número de árvores e o retreino a cada geração são valores padrão,
não ajustados; isso deve ser dito explicitamente como limitação e possível trabalho futuro.

**Cuidado metodológico.** As decisões foram tomadas nas instâncias 1 a 5 (e 1 e 2, na pré-seleção),
que também fazem parte das 15 instâncias da comparação final. Isso favorece um pouco a variante B.
O efeito deve ser pequeno, porque foram poucas opções testadas, mas vale citar no relatório.

---

## 8. Arquivos

| Arquivo | O que tem |
|---|---|
| `nsga2_surrogate.py` | A variante B: `SurrogateRF`, `SurrogateOraculo` e `rodar_nsga2_surrogate` |
| `caminho_projeto.py` | Acha as pastas do benchmark e do baseline (ao lado desta) |
| `executar.py` | Funções comuns aos experimentos (rodar uma configuração, ler a variante A, tabelas e Wilcoxon) |
| `testes_surrogate.py` | Testes S1 a S5 |
| `experimento_preselecao.py` | Decisão 1 |
| `experimento_candidatos.py` | Decisão 2 |
| `experimento_amostra_inicial_b.py` | Decisão 3 |
| `experimento_alvos.py` | Confirmação dos alvos (min-max × posto) |
| `grafico_fase3.py` | Gráficos C1 e C2 |

Os valores escolhidos estão em `../2. benchmark/protocolo.py` (`SURROGATE`, `N_CANDIDATOS_FASE3`,
`INSTANCIAS_AJUSTE`), junto com o resto do protocolo.

---

## 9. Referências

Formato ABNT (NBR 6023). Confira cada referência na fonte original antes de usar no relatório.

BREIMAN, L. Random forests. **Machine Learning**, v. 45, n. 1, p. 5-32, 2001.

CHUGH, T.; JIN, Y.; MIETTINEN, K.; HAKANEN, J.; SINDHYA, K. A surrogate-assisted reference vector
guided evolutionary algorithm for computationally expensive many-objective optimization.
**IEEE Transactions on Evolutionary Computation**, v. 22, n. 1, p. 129-142, 2018.

JONES, D. R.; SCHONLAU, M.; WELCH, W. J. Efficient global optimization of expensive black-box
functions. **Journal of Global Optimization**, v. 13, n. 4, p. 455-492, 1998.

PEDREGOSA, F. et al. Scikit-learn: machine learning in Python. **Journal of Machine Learning
Research**, v. 12, p. 2825-2830, 2011.

WILCOXON, F. Individual comparisons by ranking methods. **Biometrics Bulletin**, v. 1, n. 6,
p. 80-83, 1945.

## Gancho para a variante C (Fase 5)

Em 10/11/2026, `rodar_nsga2_surrogate` ganhou o parâmetro opcional `gerador_extra` (padrão `None`).
Quando ele é uma função, ela recebe o contexto da geração (geração, arquivo de avaliações, população,
limites) e devolve vetores x que entram como candidatos **extras** na pré-seleção. É assim que o
LLM da variante C (`5. llm/`) propõe candidatos. Com `gerador_extra=None`, a variante B é
**idêntica** à de antes (demonstração 0,139; S1 a S5 passam; teste L1 da Fase 5 confirma as mesmas
avaliações e o mesmo delta_HV da Fase 4). O histórico de cada geração agora também guarda
`n_extra` e `n_extra_escolhidos` (quantos extras foram propostos e quantos o RF escolheu).

