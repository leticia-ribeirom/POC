# 6. comparacao_final — Comparação final A × B × C

Fase 6 do POC I (10/11/2026; refeita com D = 5, 10 e 20 em 12/11/2026). Junta as três variantes nas **mesmas execuções** e responde às duas
partes da hipótese:

> Combinar LLM (gerando candidatos) e surrogate (filtrando candidatos) permite atingir os mesmos
> níveis de qualidade com **menos avaliações reais**, ou uma **qualidade melhor com o mesmo
> orçamento**, do que o NSGA-II puro e o NSGA-II + surrogate, segundo os indicadores do COCO.

Esta fase **não roda nenhum algoritmo nem chama o Claude**: lê os dados do COCO gravados nas Fases 4
(A, B e busca aleatória) e 5 (C e os controles) e monta uma cópia só com as execuções do escopo da
variante C.

| Item | Valor |
|---|---|
| Escopo | 15 funções (uma por grupo: f1, f3, f5, f7, f9, f20, f22, f24, f26, f35, f37, f39, f46, f48, f53) × **D = 5, 10 e 20** × instâncias 1 a 15 = **225 execuções por variante e dimensão (675 no total)** |
| Pareamento | mesma função, dimensão, instância e seed para todas as variantes |
| Orçamento | 30 × D = 150, 300 e 600 avaliações reais; amostra inicial 40; população 20 |
| Variantes | busca aleatória, A (NSGA-II), B (+ Random Forest), C (+ Random Forest + Claude); os dois controles da C só nas tabelas |

O script trata várias dimensões (tabelas por dimensão, um resumo comparando as dimensões e gráficos
com um painel por dimensão) e só inclui as dimensões em que todas as variantes estão completas, com um
aviso para as que faltam. Rodado no computador da aluna em 12/11/2026, com as três dimensões.

## Como rodar

```
cd "6. comparacao_final"
python analise_final.py        # ~1 min
```

Precisa das pastas `exdata/` das Fases 4 e 5 (dados brutos do COCO, que não vão no zip). Se faltarem,
o script avisa: recrie com `python rodar_tudo.py --fase 4` e `--fase 5` (a Fase 5 refaz a variante C
**só do cache**, sem chamar o Claude) ou copie as pastas.

## Resultados (12/11/2026)

### Resumo

| D | Orçamento | A | B | **C** | C vence B | p (Holm) | C vence o controle "perturba" | C vence A | C atinge o final de A com | C melhor em |
|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 150 | 0,237 | 0,191 | **0,188** | 58% | 0,003 | **62% (p = 0,0002)** | 75% | 71% do orçamento | 9 de 15 |
| 10 | 300 | 0,243 | 0,214 | **0,206** | 57% | 0,004 | **58% (p = 0,001)** | 77% | 76% do orçamento | 12 de 15 |
| 20 | 600 | 0,263 | 0,249 | **0,243** | 58% | 0,035 | 52% (p = 0,85): **empate** | 66% | 77% do orçamento | 9 de 15 |

Medianas do delta_HV final (menor é melhor). Nas 675 execuções juntas, C vence B em 57%
(p = 3 × 10⁻⁶) e A em 73% (p = 2 × 10⁻³⁸).

### 1. Qualidade melhor com o mesmo orçamento? **Sim, nas três dimensões.**

| D | Aleatória | A | B | C | falso "perturba" | falso "aleatório" |
|---|---|---|---|---|---|---|
| 5 | 0,375 | 0,237 | 0,191 | **0,188** | 0,199 | 0,187 |
| 10 | 0,525 | 0,243 | 0,214 | **0,206** | 0,217 | 0,216 |
| 20 | 0,673 | 0,263 | 0,249 | 0,243 | **0,230** | 0,251 |

| Comparação pareada (p com Holm) | D = 5 | D = 10 | D = 20 |
|---|---|---|---|
| B × A | 74%, p = 2 × 10⁻¹⁴ | 69%, p = 5 × 10⁻¹⁰ | 66%, p = 1 × 10⁻⁵ |
| **C × B** | **58%, p = 0,003** | **57%, p = 0,004** | **58%, p = 0,035** |
| C × A | 75%, p = 3 × 10⁻¹⁷ | 77%, p = 1 × 10⁻¹⁴ | 66%, p = 2 × 10⁻⁸ |
| C × falso "perturba" (sem Holm) | 62%, p = 0,0002 | 58%, p = 0,001 | 52%, p = 0,85 |
| C × falso "aleatório" (sem Holm) | 57%, p = 0,001 | 64%, p = 4 × 10⁻⁶ | 59%, p = 0,017 |

Queda da mediana: de A para B, 19%, 12% e 5% (D = 5, 10, 20); de B para C, mais 2%, 4% e 2%.

- **C é melhor que A e que B nas três dimensões**, com significância depois da correção de Holm.
- **Em D = 5 e 10, o ganho é do Claude:** C também vence os dois controles, que têm os mesmos 120
  candidatos por geração. Ter mais candidatos não explica o ganho.
- **Em D = 20, não dá para atribuir o ganho ao Claude:** C vence B, mas o controle "perturba" (cópias
  das boas soluções com ruído) também vence B, com mediana até menor (0,230 × 0,243), e C empata com
  ele. Com 20 variáveis, o que ajuda é explorar perto das boas soluções; o Claude não acrescenta nada
  a isso. Uma explicação possível, a confirmar: com 20 variáveis e só 20 exemplos no prompt, o
  Claude tem pouca informação para enxergar padrões, e as propostas viram, na prática, perturbações
  locais (o RF gasta 84% das avaliações nelas, contra 47% em D = 5).
- **O ganho do surrogate cai com a dimensão** (19% → 12% → 5%), como já se via na Fase 4; o do Claude
  fica pequeno e estável (2% a 4%).

### 2. Mesma qualidade com menos avaliações? **Sim, na maioria das execuções.**

Primeira avaliação em que a variante atinge o delta_HV **final** da outra, na mesma execução
(mediana entre as execuções que atingem; gráfico F4):

| D | B atinge o final de A | **C atinge o final de A** | C atinge o final de B |
|---|---|---|---|
| 5 | 74% das execuções, com 75% do orçamento | **75%, com 71% (29% menos avaliações)** | 58%, com 83% |
| 10 | 69%, com 80% | **77%, com 76% (24% menos)** | 57%, com 82% |
| 20 | 66%, com 84% | **66%, com 77% (23% menos)** | 58%, com 80% |

C chega à qualidade final de A mais cedo que B nas três dimensões, economizando de 23% a 29% das
avaliações reais nas execuções em que chega lá.

### 3. Onde ajuda (gráfico F3)

| D | Melhor mediana: A | B | C |
|---|---|---|---|
| 5 | 0 | 6 | **9** |
| 10 | 0 | 3 | **12** |
| 20 | 2 | 4 | **9** |

- **Ajuda de forma consistente:** f05 (separável + mal-condicionada; C vence B em 67%, 80% e 87%),
  f53 (fracamente estruturada × 2), f26 e f37 (mal-condicionada + multimodal).
- **Não ajuda de forma consistente:** f01 (separável × 2, a mais fácil, em que B já vai bem) e f03.
- **Muda com a dimensão:** f46 (multimodal × 2) é o caso mais forte em D = 10 (surrogate pior que A,
  C melhor que os dois), mas em D = 5 e 20 a diferença é pequena; em f07 e f24 (um objetivo multimodal
  com um simples), C é a melhor em uma dimensão e fica atrás de B nas outras. Com 15 instâncias por função, as
  diferenças por função são ruidosas: a leitura confiável é a agregada (seções 1 e 2).

### 4. Convergência e ECDF do COCO (gráficos F2 e F1)

- **F2:** as curvas se separam logo depois da amostra inicial (40 avaliações). A distância entre A
  e as variantes com surrogate diminui com a dimensão; C termina abaixo de B nas três dimensões, com
  diferença pequena.
- **F1 (ECDF oficial do COCO):** leia o valor no **fim do orçamento**, em log10(30) ≈ 1,5; só até ali
  há dados (a parte depois do 7 é um resumo próprio do cocopp e não é usada aqui). Em D = 10, C e B
  atingem cerca de 15% dos pares (função, alvo), A cerca de 13% e a busca aleatória cerca de 7% (lido
  no gráfico, aproximado). Como na Fase 4, a diferença é pequena porque a maioria dos 58 alvos (até
  delta_HV = 10⁻⁴) é inalcançável com 30 × D avaliações. (No projeto está a ECDF de D = 10; as de
  D = 5 e 20 são geradas ao rodar o script.)

### 5. Custo

| D | A | B | C (mediana por execução) | Chamadas ao Claude |
|---|---|---|---|---|
| 5 | 0,01 s | 0,35 s | 53 s | 1.350 (6 por execução), ~9 s cada* |
| 10 | 0,03 s | 1,2 s | 176 s | 2.925 (13 por execução), 13,7 s cada |
| 20 | 0,06 s | 5,7 s | 665 s | 6.300 (28 por execução), 23,3 s cada |

Ao todo, 10.575 chamadas ao Claude, **nenhuma falha**, cerca de 25 h de execução no computador da
aluna e **nenhum custo em dinheiro** (assinatura). *Em D = 5, a maioria das execuções saiu do cache
(a primeira rodada foi interrompida antes de gravar as estatísticas), então o tempo por chamada foi
medido em só 20 chamadas.

No cenário que motiva o trabalho, em que cada avaliação real custa horas, alguns minutos por execução
são desprezíveis perto de economizar 23% a 29% das avaliações. Aqui as funções do COCO custam
microssegundos, por isso o tempo de computação não é a métrica certa para julgar o método.

### 6. Conclusão e limites

**A hipótese se confirma nas três dimensões testadas**: com o mesmo orçamento, C termina melhor que A
e que B; e C alcança a qualidade final de A gastando de 23% a 29% menos avaliações reais. **Atribuir
o ganho sobre B ao LLM só é possível em D = 5 e 10**, onde C também supera os controles; em D = 20, um
gerador simples de perturbações locais rende o mesmo.

Limites:
- 15 funções (uma por grupo), 15 instâncias por função, uma execução por instância (protocolo do COCO).
- Um modelo (Claude Haiku 5.5), um prompt e uma configuração, escolhidos antes dos resultados e sem
  ajuste. Um modelo maior, ou mais exemplos no prompt em D = 20, são perguntas para trabalho futuro.
- O ganho de C sobre B é pequeno (2% a 4% na mediana), embora consistente.

## Arquivos

| Arquivo | O que tem |
|---|---|
| `analise_final.py` | monta as pastas do COCO só com o escopo, calcula tudo e gera os gráficos |
| `caminho_projeto.py` | acha as pastas das outras fases |
| `resultados/final_resumo.txt` | todas as tabelas |
| `resultados/final_finais.csv` | delta_HV final de cada execução, todas as variantes |
| `resultados/F1_ecdf_10D.png` | ECDF oficial do COCO em D = 10 (A, B, C, aleatória, best 2016); as de D = 5 e 20 saem ao rodar o script |
| `resultados/F2_convergencia.png` | mediana do delta_HV ao longo do orçamento |
| `resultados/F3_grupos.png` | A, B e C por grupo de funções |
| `resultados/F4_economia.png` | quanto do orçamento C e B precisam para chegar onde A (e B) termina |
| `ppdata/` | análise completa do cocopp (`ppdata/index.html`; não vai no zip) |
| `exdata/` | cópia dos dados do COCO só com o escopo (não vai no zip; recriada pelo script) |

## Referências

HANSEN, N.; AUGER, A.; ROS, R.; MERSMANN, O.; TUŠAR, T.; BROCKHOFF, D. COCO: a platform for
comparing continuous optimizers in a black-box setting. **Optimization Methods and Software**,
v. 36, n. 1, p. 114-144, 2021.

HOLM, S. A simple sequentially rejective multiple test procedure. **Scandinavian Journal of
Statistics**, v. 6, n. 2, p. 65-70, 1979.

WILCOXON, F. Individual comparisons by ranking methods. **Biometrics Bulletin**, v. 1, n. 6,
p. 80-83, 1945.
