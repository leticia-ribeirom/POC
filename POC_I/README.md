# POC I — Algoritmos evolutivos multiobjetivo mais eficientes com modelo substituto e LLM

Leticia Ribeiro Miranda · Orientadora: Profa. Gisele Lobo Pappa · UFMG

O projeto compara três variantes sob um orçamento curto de avaliações reais:
**A** = NSGA-II puro (baseline), **B** = NSGA-II + surrogate (Random Forest) e
**C** = NSGA-II + surrogate + LLM (o Claude, chamado pelo Claude Code com a assinatura da aluna:
sem chave de API e sem custo extra).

Na reunião de 13/10/2026, a orientadora sugeriu trocar o benchmark pela suíte **`bbob-biobj`** da
plataforma COCO e usar os **indicadores do próprio COCO**. O projeto recomeçou a partir daí:
**todos os testes, gráficos e decisões foram feitos no `bbob-biobj`.**

## Estrutura

```
POC/
└── POC_I/
    ├── README.md          ← este arquivo (visão geral)
    ├── CONTEXTO_PROJETO.md ← contexto completo e onde parei (para quem chega agora, inclusive IAs)
    ├── PLANO_POC_I.md     ← plano do POC I e todas as decisões do projeto
    ├── requirements.txt   ← bibliotecas e versões usadas
    ├── rodar_tudo.py      ← roda tudo, na ordem certa
    ├── 1. baseline/       ← o NSGA-II (variante A) rodando no bbob-biobj
    ├── 2. benchmark/      ← o benchmark (bbob-biobj + COCO), usado por todas as variantes
    ├── 3. surrogate/      ← a variante B: NSGA-II + Random Forest
    ├── 4. comparacao_ab/  ← a comparação completa A × B (o surrogate ajuda?)
    ├── 5. llm/            ← a variante C: o Claude propõe candidatos, o Random Forest julga
    ├── 6. comparacao_final/ ← A × B × C nas mesmas execuções (a resposta à hipótese)
    └── documentos/        ← figura do funil (uma geração do método)
```

| Pasta | O que tem | Principais resultados |
|---|---|---|
| **`1. baseline/`** | O NSGA-II em DEAP, os testes de correção, o experimento completo (2.475 execuções) e os experimentos de decisão (população e amostra inicial) | delta_HV mediano 0,25 / 0,28 / 0,30 (D = 5 / 10 / 20); melhor que a busca aleatória em 84% / 98% / 100% das execuções; população 20, amostra inicial 40 |
| **`2. benchmark/`** | A suíte `bbob-biobj` (55 funções de 2 objetivos, 15 grupos), o protocolo (D = 5, 10, 20; instâncias 1 a 15; orçamento 30 × D), os indicadores do COCO e a busca aleatória (o piso) | 4/4 testes do benchmark passam |
| **`3. surrogate/`** | A variante B (NSGA-II + Random Forest), os testes S1 a S5 e os experimentos que escolheram a pré-seleção (LCB), os candidatos (100), a amostra inicial (40) e os alvos do modelo (min-max) | nas instâncias 1 a 5 (amostra 20), delta_HV mediano 0,19 / 0,23 / 0,27 contra 0,25 / 0,27 / 0,28 da variante A; melhor em 62% a 71% das execuções |
| **`4. comparacao_ab/`** | A × B × busca aleatória nas 2.475 execuções, curvas ECDF do COCO, economia de avaliações, grupos de funções, qualidade do Random Forest e custo | B melhor que A nas três dimensões: 0,215 / 0,251 / 0,282 contra 0,252 / 0,280 / 0,299; vence em 64% a 66% das execuções (p < 10⁻¹⁵); quando alcança a qualidade final de A, gasta 74% a 80% do orçamento |
| **`5. llm/`** | A variante C (o Claude propõe 20 candidatos por geração, que disputam o filtro do RF com os 100 do cruzamento), os testes L1 a L8, o piloto e o experimento com o Claude, e dois controles com "LLM falso" | 675 execuções (15 funções × D = 5, 10, 20): **C é melhor que B nas três dimensões** (vence em 57% a 58%); em D = 5 e 10 também vence os dois controles com "LLM falso"; em D = 20 empata com o controle "perturba"; 10.575 chamadas sem falhas, sem custo extra |
| **`6. comparacao_final/`** | A × B × C nas 675 execuções do escopo da variante C (15 funções × D = 5, 10, 20): Wilcoxon com Holm, economia de avaliações, grupos de funções, convergência, ECDF do COCO e custo | **hipótese confirmada no escopo testado**: C termina melhor que A e B nas três dimensões (D = 10: 0,206 × 0,243 × 0,214) e atinge a qualidade final de A com 23% a 29% menos avaliações; o ganho sobre B é atribuível ao LLM em D = 5 e 10 |
| **`documentos/`** | `figuras/F1_funil_metodo.png` (uma geração do método) | — |

Cada pasta tem o próprio `README.md`, com passo a passo, decisões e referências. O benchmark
explica o problema e como a qualidade é medida; o baseline é o algoritmo rodando nele. Os
scripts do baseline buscam o benchmark na pasta vizinha, então as duas precisam ficar lado a lado
dentro de `POC_I`.

## Como rodar

No VS Code, abra a pasta **`POC_I`** (**File → Open Folder**) e, no terminal
(**Terminal → New Terminal**), crie o ambiente e instale as bibliotecas (uma vez só):

| Windows | Mac / Linux / WSL |
|---|---|
| `python -m venv .venv` | `python3 -m venv .venv` |
| `.venv\Scripts\activate` | `source .venv/bin/activate` |

```bash
pip install -r requirements.txt
```

O `requirements.txt` fixa as versões usadas. A mais importante é o **scikit-learn 1.8.0**: com
outra versão, o Random Forest muda e os números da variante B não se reproduzem exatamente.

Depois, **um comando roda tudo**, na ordem certa:

```bash
python rodar_tudo.py              # reproduz TUDO (~5 h), inclusive a variante C com o Claude a partir
                                  #   do cache (5. llm/cache_llm/): sem chamar o Claude nem gastar limite
python rodar_tudo.py --claude     # igual, mas chama o Claude para o que faltar no cache (+ piloto)
python rodar_tudo.py --rapido     # só os testes e as demonstrações (~2 min; nunca chama o Claude)
python rodar_tudo.py --fase 5     # só uma pasta (1 = baseline, 2 = benchmark, 3 = surrogate,
                                  #   4 = A × B, 5 = LLM, 6 = final); --fase 5 --claude inclui o Claude
python rodar_tudo.py --lista      # mostra as etapas sem rodar
```

| # | Etapa | Pasta | Tempo |
|---|---|---|---|
| 1–2 | Lista das 55 funções e testes do benchmark (B1 a B4) | `2. benchmark` | segundos |
| 3–4 | Demonstração do NSGA-II e testes de correção (T1 a T6) | `1. baseline` | ~30 s |
| 5–6 | Baseline completo (2.475 execuções) + análise do COCO + gráfico G1 | `1. baseline` | ~5 min |
| 7–8 | Decisão da população + gráfico P1 | `1. baseline` | ~10 min |
| 9–10 | Decisão da amostra inicial + gráfico A1 | `1. baseline` | ~6 min |
| 11–12 | Demonstração e testes da variante B (S1 a S5) | `3. surrogate` | ~3 min |
| 13 | Decisão: regra de pré-seleção | `3. surrogate` | ~25 min |
| 14 | Decisão: candidatos por geração | `3. surrogate` | ~1 h |
| 15 | Decisão: amostra inicial na variante B | `3. surrogate` | ~40 min |
| 16–17 | Confirmação dos alvos do Random Forest + gráficos C1 e C2 | `3. surrogate` | ~50 min |
| 18–19 | Comparação completa A × B + análise (tabelas, gráficos E1 a E5, ECDF) | `4. comparacao_ab` | ~1 h |
| 20–21 | Demonstração e testes da variante C (L1 a L8), com o LLM falso | `5. llm` | ~1 min |
| 22–23 | Controles: variante C com LLM falso (aleatório e perturba) | `5. llm` | ~5 min |
| 24 | Variante C com o Claude (675 execuções): **sem `--claude`, refeita só do cache** (idêntica, sem chamar o Claude; pulada se `cache_llm/` estiver vazio); **com `--claude`**, chama o Claude para o que faltar | `5. llm` | minutos do cache; ~25 h chamando |
| — | **Só com `--claude`:** piloto (39 chamadas) | `5. llm` | ~10 min |
| 25 | Análise da variante C (tabelas, gráficos L1 e L2) | `5. llm` | segundos |
| 26 | Comparação final A × B × C (tabelas, gráficos F1 a F4, ECDF do COCO) | `6. comparacao_final` | ~1 min |

**Para reproduzir a variante C com o Claude sem chamar o Claude,** a pasta `5. llm/cache_llm/`
(as ~10.500 respostas guardadas, de D = 5, 10 e 20, mais as 39 do piloto) precisa estar no projeto.
Ela já está aqui; guarde-a sempre junto com o projeto (e no git). Sem ela, a análise ainda mostra o resultado do Claude,
lido de `5. llm/resultados/finais_C_Claude.csv`.

**Sobre o Claude (Fase 5):** ele é chamado pelo **Claude Code** com o login da sua **assinatura
(Pro/Max)**: sem chave de API e sem cobrança por uso; as chamadas contam no limite de uso do chat
e, quando o limite acaba, o script espera e continua. A variável `ANTHROPIC_API_KEY` **não deve
estar definida** (com ela, o Claude Code cobraria por uso): o `rodar_tudo.py` e o código da Fase 5
a retiram do ambiente de qualquer forma. Antes, instale o Claude Code, rode `claude` uma vez e
faça login com a sua conta; deixe os "créditos de uso" desligados. Detalhes em `5. llm/README.md`.

O `rodar_tudo.py` chama cada script com o mesmo Python (o do `.venv`) e de dentro da pasta
certa, então funciona igual no Windows, no Mac e no Linux. Se uma etapa falhar, ele para e diz
qual foi. Também dá para rodar um script sozinho: entre na pasta (`cd "1. baseline"`, com aspas
por causa do espaço) e rode `python nome_do_script.py`.

As pastas `exdata/` e `ppdata/` (dados brutos e análise do COCO) não vão no zip nem no git; elas
são recriadas quando você roda os experimentos. A análise completa do COCO fica em
`1. baseline/ppdata/index.html`.

## Plano do POC I

O plano completo, com todas as decisões e as evidências, está em **`PLANO_POC_I.md`**.
Resumo:

| Fase | O que fazer | Situação |
|---|---|---|
| 1. Baseline | NSGA-II validado e rodado no benchmark; população e amostra inicial testadas (`1. baseline/`) | ✅ |
| 2. Benchmark | `bbob-biobj`, protocolo e indicadores do COCO (`2. benchmark/`) | ✅ |
| 3. Surrogate | variante B: Random Forest com pré-seleção LCB; 100 candidatos → 20 avaliados (`3. surrogate/`) | ✅ |
| 4. A × B | experimento completo (15 instâncias) + análise do COCO (`4. comparacao_ab/`) | ✅ |
| 5. LLM | variante C com o Claude no subconjunto (15 funções × D = 5, 10, 20) (`5. llm/`) | ✅ |
| 6. A × B × C | comparação final, ECDF, economia de avaliações, custo (`6. comparacao_final/`) | ✅ (D = 5, 10 e 20) |
| Entregas | relatório (artigo IEEE), vídeo pitch, pôster | ✅ (pôster apresentado em 27/11/2026; relatório entregue em 01/12/2026) |

**Decisões fechadas em 09/11/2026:** orçamento 30 × D; amostra inicial 40 em todas as variantes
(o baseline foi refeito); Random Forest com 100 árvores, retreino a cada geração e alvos min-max.
**Decidido em 09/11/2026 (Fase 5):** o Claude é chamado pelo Claude Code com a assinatura, sem API
paga. **Em 10/11/2026:** configuração da variante C mantida (modelo haiku, 20 propostas por
geração somadas aos 100 candidatos, prompt), escolhida antes dos resultados e sem ajuste; o Latin
Hypercube na amostra inicial fica como sugestão não testada. Em 10/11/2026, a variante C foi ampliada para D = 5 e 20
(rodada em 11 e 12/11/2026).
**O projeto está concluído:** todas as fases rodaram e os resultados finais estão em
`6. comparacao_final/README.md`. Os pontos discutidos com a orientadora estão em `PLANO_POC_I.md`, seção 7.