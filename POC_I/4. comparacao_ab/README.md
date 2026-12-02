# 4. Comparação A × B — o surrogate ajuda?

Esta pasta contém a **Fase 4**: a comparação completa da variante A (NSGA-II puro) com a variante
B (NSGA-II + Random Forest) no protocolo do projeto, com os indicadores do COCO. Ela usa o
benchmark de `../2. benchmark`, o NSGA-II de `../1. baseline` e a variante B de `../3. surrogate`,
sem mudar nada neles.

> **Resposta curta.** Sim. Com o mesmo orçamento e as mesmas seeds, a variante B termina mais perto
> da melhor fronteira conhecida que a variante A **nas três dimensões** (Wilcoxon pareado,
> p < 10⁻¹⁵ em cada dimensão), vencendo em 64% a 66% das 2.475 execuções. Quando B alcança a
> qualidade final de A, ela faz isso gastando de 74% a 80% do orçamento (mediana). A vantagem é
> maior em D = 5 e 10 do que em D = 20, e não aparece nos grupos de funções multimodais. O custo é
> tempo de computação: B leva de 37 a 117 vezes mais tempo por execução, por causa do Random Forest.

**Conteúdo**

1. [Passo a passo para rodar](#1-passo-a-passo-para-rodar)
2. [O que foi comparado](#2-o-que-foi-comparado)
3. [Resultado por dimensão](#3-resultado-por-dimensão)
4. [Curvas ECDF do COCO](#4-curvas-ecdf-do-coco)
5. [Economia de avaliações](#5-economia-de-avaliações)
6. [Por grupo de funções](#6-por-grupo-de-funções)
7. [O Random Forest e o custo](#7-o-random-forest-e-o-custo)
8. [As decisões da Fase 3 ficaram "sob medida"?](#8-as-decisões-da-fase-3-ficaram-sob-medida)
9. [Leitura geral e limitações](#9-leitura-geral-e-limitações)
10. [Arquivos](#10-arquivos)

---

## 1. Passo a passo para rodar

Mesmo ambiente das outras pastas (`pip install -r ../requirements.txt`, com o **scikit-learn
1.8.0**).

```bash
cd "4. comparacao_ab"
python experimento_ab.py     # ~1 h com 2 núcleos (A, B e busca aleatória, 2.475 execuções cada)
python analise_ab.py         # ~3 min (tabelas, gráficos e as curvas ECDF do COCO)
```

A variante B é a parte lenta. Ela roda em duas partes, uma em cada núcleo, divididas **por função**,
e as duas pastas do COCO são juntadas no fim numa só (`exdata/B_NSGA+RF`), para o `cocopp` tratá-la
como um único algoritmo. A análise completa do COCO fica em `ppdata/index.html`.

---

## 2. O que foi comparado

| Item | Valor |
|---|---|
| Benchmark | `bbob-biobj`: 55 funções × D = 5, 10, 20 × instâncias 1 a 15 = **2.475 execuções por algoritmo** |
| Orçamento | 30 × D avaliações reais (150, 300, 600) |
| Seeds | o número da instância, **igual para A e B**: as duas partem da mesma amostra inicial |
| Comum | população 20, amostra inicial 40, SBX e mutação polinomial do NSGA-II |
| **A** (`A_NSGA2`) | NSGA-II puro: 20 filhos por geração, todos avaliados |
| **B** (`B_NSGA+RF`) | 100 candidatos por geração; Random Forest (100 árvores, scikit-learn 1.8.0) com pré-seleção LCB escolhe 20 |
| Piso | busca aleatória (`Aleatoria`) com o mesmo orçamento |

Configurações em `../2. benchmark/protocolo.py`; justificativas em `../PLANO_POC_I.md`.

---

## 3. Resultado por dimensão

`resultados/ab_resumo.txt`. Mediana do delta_HV final (quartis 25%–75%); menor é melhor.

| D | Orçamento | A: NSGA-II | B: NSGA-II + RF | Busca aleatória | B melhor que A | Wilcoxon pareado | A ≤ 0,1 | B ≤ 0,1 |
|---|---|---|---|---|---|---|---|---|
| 5 | 150 | 0.252 (0.128–0.400) | **0.215** (0.113–0.381) | 0.384 | **66%** | p = 1 × 10⁻¹⁸ | 19% | 22% |
| 10 | 300 | 0.280 (0.147–0.441) | **0.251** (0.124–0.408) | 0.594 | **64%** | p = 2 × 10⁻¹⁷ | 16% | 20% |
| 20 | 600 | 0.299 (0.178–0.472) | **0.282** (0.167–0.443) | 0.727 | **64%** | p = 1 × 10⁻¹⁶ | 12% | 16% |

- **Nas 2.475 execuções juntas:** B é melhor em 65% (p = 10⁻⁴⁹); a mediana da diferença (B − A) é −0,018.
- **Por função** (mediana das 15 instâncias): B é melhor que A em **44 de 55** funções em D = 5,
  **44 de 55** em D = 10 e **34 de 55** em D = 20.
- A vantagem **diminui com a dimensão**: com mais variáveis, o Random Forest tem menos exemplos por
  variável para aprender.

**Gráfico `resultados/E2_convergencia_ab.png`:** mediana do delta_HV ao longo do orçamento. As
curvas de A e B começam juntas (mesma amostra inicial) e se separam depois de algumas gerações, com
B sempre abaixo; em D = 20 elas ficam mais próximas.

---

## 4. Curvas ECDF do COCO

**Gráficos `resultados/E1_ecdf_05D.png`, `E1_ecdf_10D.png`, `E1_ecdf_20D.png`** (a análise oficial
do COCO, com o "best 2016" como referência). O eixo horizontal é log10(avaliações / D); o orçamento
termina em log10(30) ≈ 1,5, e só até ali há dados.

No fim do orçamento, a fração dos 58 alvos de qualidade atingidos é um pouco maior para B do que
para A nas três dimensões (lido no gráfico, aproximado: cerca de 14% × 13% em D = 5, 13% × 12% em
D = 10 e 12% × 11% em D = 20). A diferença na ECDF é pequena porque a maioria dos 58 alvos (que vão
até delta_HV = 10⁻⁴) é inalcançável com 30 × D avaliações para qualquer uma das variantes; a
diferença aparece nos alvos intermediários, que é o que as seções 3 e 5 medem com mais detalhe.

---

## 5. Economia de avaliações

Esta medida responde diretamente à primeira parte da hipótese ("a mesma qualidade com menos
avaliações reais"). Para cada execução, procura-se a **primeira avaliação em que B atinge o
delta_HV final de A** (mesma função, dimensão e instância).

| D | Orçamento | B alcança a qualidade final de A | Quando alcança: mediana | Economia |
|---|---|---|---|---|
| 5 | 150 | em 66% das execuções | 111 avaliações (74% do orçamento) | ~26% |
| 10 | 300 | em 64% das execuções | 232 avaliações (77% do orçamento) | ~23% |
| 20 | 600 | em 64% das execuções | 482 avaliações (80% do orçamento) | ~20% |

**Gráfico `resultados/E4_economia_avaliacoes.png`:** para cada fração do orçamento gasta por B, a %
de execuções em que B já atingiu a qualidade final de A.

**Leitura:** quando o surrogate funciona, ele economiza **de 20% a 26% das avaliações reais**. Nas
outras execuções (34% a 36%), B não chega à qualidade final de A dentro do orçamento: o filtro nem
sempre acerta.

---

## 6. Por grupo de funções

**Gráfico `resultados/E3_grupos_ab.png`** (D = 10) e tabelas completas das três dimensões em
`resultados/ab_resumo.txt`. Mediana do delta_HV final em D = 10:

| Grupo | A | B |
|---|---|---|
| separável + separável | 0.154 | **0.138** |
| separável + moderada | 0.122 | **0.087** |
| separável + mal-condicionada | 0.246 | **0.225** |
| separável + multimodal | 0.308 | **0.282** |
| separável + fracamente estruturada | 0.197 | **0.161** |
| moderada + moderada | 0.117 | **0.093** |
| moderada + mal-condicionada | 0.285 | **0.244** |
| moderada + multimodal | **0.309** | 0.313 |
| moderada + fracamente estruturada | 0.202 | **0.138** |
| mal-condicionada + mal-condicionada | 0.293 | **0.272** |
| mal-condicionada + multimodal | **0.346** | 0.374 |
| mal-condicionada + fracamente estruturada | 0.363 | **0.300** |
| multimodal + multimodal | **0.414** | 0.429 |
| multimodal + fracamente estruturada | **0.333** | 0.366 |
| fracamente estruturada + fracamente estruturada | 0.368 | 0.367 |

- **Onde B mais ajuda:** funções com objetivos moderados, separáveis ou fracamente estruturados
  combinados com algo mais simples (ganhos de 0,02 a 0,06 na mediana).
- **Onde B não ajuda:** os grupos em que um objetivo **multimodal** (muitos ótimos locais) se
  combina com outro difícil (moderado, mal-condicionado, multimodal ou fracamente estruturado).
  Neles, a mediana de B fica um pouco pior que a de A em D = 10; com um objetivo separável, B ainda
  ajuda. Um modelo treinado com poucas
  centenas de pontos não consegue representar uma paisagem com muitos vales, e o filtro passa a
  escolher mal. **Era o caso em que um gerador de candidatos melhor, como o LLM da variante C, poderia
  fazer diferença** (na Fase 6, C melhorou f26 e f37, que estão nesses grupos, e f46 em D = 10).

---

## 7. O Random Forest e o custo

**Qualidade da previsão** (`resultados/surrogate_tau.csv`, gráfico **`E5_tau_surrogate.png`**): o tau
de Kendall mede se a ordem prevista para os 20 escolhidos concorda com a ordem real (1 = perfeita,
0 = acaso).

| D | Média | Primeira geração | Última geração | Gerações com tau > 0 |
|---|---|---|---|---|
| 5 | 0.61 | 0.59 | 0.65 | 100% |
| 10 | 0.62 | 0.56 | 0.69 | 100% |
| 20 | 0.65 | 0.52 | 0.73 | 100% |

O modelo **aprende ao longo da execução**: a concordância cresce à medida que entram mais avaliações
reais no treino.

**Custo computacional** (`resultados/execucoes_ab.csv`): tempo médio por execução.

| D | A | B | B / A |
|---|---|---|---|
| 5 | 0,010 s | 0,36 s | 37× |
| 10 | 0,023 s | 1,16 s | 50× |
| 20 | 0,050 s | 5,85 s | 117× |

O tempo extra vem de treinar o Random Forest a cada geração. **No cenário real que o projeto
simula, isso não pesa:** se cada avaliação real levasse 1 hora, uma execução em D = 10 levaria
300 horas de avaliações, e os ~6 segundos do Random Forest seriam desprezíveis. Economizar 23% das
avaliações seria economizar ~70 horas.

---

## 8. As decisões da Fase 3 ficaram "sob medida"?

As decisões da variante B (pré-seleção, candidatos, amostra inicial, alvos) foram tomadas nas
instâncias 1 a 5. Se elas tivessem ficado ajustadas demais a essas instâncias, a vantagem de B
apareceria nelas e sumiria nas outras. Não foi o que aconteceu:

| Instâncias | D | A | B | B melhor que A | Wilcoxon |
|---|---|---|---|---|---|
| ajuste (1 a 5) | 5 | 0.219 | 0.175 | 66% | p = 4 × 10⁻⁷ |
| ajuste (1 a 5) | 10 | 0.254 | 0.220 | 63% | p = 3 × 10⁻⁶ |
| ajuste (1 a 5) | 20 | 0.270 | 0.258 | 67% | p = 8 × 10⁻⁷ |
| **novas (6 a 15)** | 5 | 0.275 | 0.235 | **65%** | p = 6 × 10⁻¹³ |
| **novas (6 a 15)** | 10 | 0.290 | 0.265 | **64%** | p = 1 × 10⁻¹² |
| **novas (6 a 15)** | 20 | 0.310 | 0.296 | **63%** | p = 2 × 10⁻¹¹ |

Nas instâncias que não foram usadas nas decisões, B vence A na **mesma proporção** (63% a 65%). As
instâncias 6 a 15 são só um pouco mais difíceis para as duas variantes. O cuidado metodológico
apontado na Fase 3 não se confirmou como problema.

---

## 9. Leitura geral e limitações

**O que a Fase 4 mostra:**
1. O surrogate **ajuda**: melhor qualidade com o mesmo orçamento nas três dimensões, e, quando
   alcança a qualidade final do NSGA-II puro, faz isso com 20% a 26% menos avaliações reais.
2. A ajuda é **moderada** (mediana do delta_HV de 0,02 a 0,04 menor) e **não universal**: B perde
   em cerca de um terço das execuções e não ajuda nas funções multimodais.
3. A vantagem diminui com a dimensão.
4. Há espaço para melhorar: no teste S4 da Fase 3 (D = 10, instância 1), um surrogate perfeito
   levou a mediana de 0,274 para 0,139. A variante C (LLM) foi a tentativa seguinte e melhorou B nas
   três dimensões (`../5. llm` e `../6. comparacao_final`).

**Limitações para citar no artigo:**
- Random Forest com valores padrão (100 árvores, retreino a cada geração), não ajustados.
- As decisões da variante B usaram as instâncias 1 a 5, que também estão na comparação (a seção 8
  mostra que isso não favoreceu B).
- Resultados da variante B dependem da versão do scikit-learn (1.8.0).
- Um único orçamento (30 × D).

---

## 10. Arquivos

| Arquivo | O que tem |
|---|---|
| `experimento_ab.py` | Roda A, B e a busca aleatória nas 2.475 execuções; guarda tempos e o tau do surrogate |
| `analise_ab.py` | Tabelas, Wilcoxon, economia de avaliações, gráficos E1 a E5 e o `cocopp` |
| `caminho_projeto.py` | Acha as pastas do benchmark, do baseline e do surrogate (ao lado desta) |
| `resultados/ab_resumo.txt` | Todas as tabelas (por dimensão, instâncias, função, grupo, economia, tempo, tau) |
| `resultados/ab_finais.csv` | delta_HV final de cada execução de A, B e da busca aleatória |
| `resultados/execucoes_ab.csv` | Tempo de cada execução de A e B |
| `resultados/surrogate_tau.csv` | tau de Kendall de cada geração de cada execução de B |
| `resultados/E1_ecdf_*.png` | Curvas ECDF do COCO (A, B, aleatória e best 2016) |
| `resultados/E2_convergencia_ab.png` | Convergência ao longo do orçamento |
| `resultados/E3_grupos_ab.png` | A × B por grupo de funções (D = 10) |
| `resultados/E4_economia_avaliacoes.png` | Quanto do orçamento B precisa para chegar onde A termina |
| `resultados/E5_tau_surrogate.png` | Qualidade da previsão do Random Forest ao longo das avaliações |
