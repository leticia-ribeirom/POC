# CONTEXTO DO PROJETO — leia isto primeiro

> Arquivo escrito para que uma IA (ou qualquer pessoa) entenda o projeto, o estado atual e onde
> parei, sem precisar do histórico das conversas. O plano completo, com todas as decisões e
> evidências, está em `PLANO_POC_I.md`. **Última atualização: 27/11/2026.**

---

## 1. Quem e o quê

- **Aluna:** Leticia Ribeiro Miranda, graduação em Ciência da Computação, DCC/UFMG.
- **Disciplina:** POC I (Projeto Orientado em Computação I), 2º semestre de 2026. Tipo de pesquisa: científica.
- **Orientadora:** Profa. Gisele Lobo Pappa.
- **Título:** *Algoritmos evolutivos multiobjetivo mais eficientes por meio de modelo substituto e LLM.*
  (No pôster: *Algoritmos evolutivos multiobjetivo assistidos por modelos substitutos e LLMs*; ⚠️ confirmar
  qual vai no relatório final.)
- **Ideia central:** "o LLM propõe, o surrogate julga". Em otimização cara (cada avaliação leva
  horas), gerar candidatos é barato e avaliar é caro. Em cada geração, cruzamento, mutação e um LLM
  geram muitos candidatos; um Random Forest estima a qualidade de cada um, e só os 20 mais
  promissores são avaliados de verdade.
- **Três variantes** comparadas com o mesmo orçamento e as mesmas seeds:
  - **A:** NSGA-II puro (baseline) — **pronta**.
  - **B:** NSGA-II + Random Forest (surrogate) — **pronta e comparada com A** (Fase 4).
  - **C:** NSGA-II + Random Forest + LLM (o Claude, pelo Claude Code com a assinatura) — **pronta e
    rodada no subconjunto** (15 funções × D = 5, 10, 20): melhor que A e B nas três dimensões; o
    ganho é atribuível ao LLM em D = 5 e 10 (em D = 20 empata com o controle "perturba").
- **Hipótese (versão atual, usada no pitch):** combinar LLM (gerando candidatos) e surrogate
  (filtrando candidatos) permite atingir os mesmos níveis de qualidade da aproximação da fronteira
  de Pareto com menos avaliações reais, ou uma qualidade melhor com o mesmo orçamento, do que o
  NSGA-II puro e o NSGA-II + surrogate, segundo os indicadores da plataforma COCO. (Há uma versão
  mais curta em discussão, só com "menos avaliações"; ver o plano.)

## 2. Onde parei (estado em 27/11/2026)

- **Fases concluídas:** 1 (baseline), 2 (benchmark), 3 (surrogate, 20/10/2026), 4 (comparação
  A × B, 09/11/2026), **5 (variante C com o Claude) e 6 (comparação final A × B × C), 12/11/2026**,
  no subconjunto de 15 funções × D = 5, 10 e 20.
- **Fase 7 (entregas):** pôster pronto e apresentado em 27/11/2026 (`documentos/poster/`; versões v2
  e v3 no Google Slides da aluna). **Relatório final** em artigo IEEE (LaTeX, `documentos/relatorio/`,
  para o Overleaf): rascunho pronto, a aluna revisa e reescreve; entrega em PDF no Moodle até
  **01/12/2026**, com cópia para a orientadora.
- **Pitch** (apresentação parcial) pronto: deck de 14 slides, ~5 min (usa os números antigos do
  baseline, com amostra inicial 20).
- **Decisões fechadas em 09/11/2026** (pela aluna; comunicar à orientadora): orçamento 30 × D;
  **amostra inicial 40** em todas as variantes (aplicada em `protocolo.py`; baseline refeito);
  Random Forest com 100 árvores, retreino a cada geração e alvos min-max.
- **Resultado da Fase 4:** o surrogate ajuda. B é melhor que A nas três dimensões (mediana 0,215 /
  0,251 / 0,282 contra 0,252 / 0,280 / 0,299; vence em 64% a 66% das execuções; p < 10⁻¹⁵), e,
  quando alcança a qualidade final de A, gasta 74% a 80% do orçamento. Não ajuda nos grupos em que
  um objetivo multimodal se combina com outro difícil. Detalhes em `4. comparacao_ab/README.md`.
- **Fase 5 (variante C) concluída no subconjunto** (`5. llm/`, 10/11/2026):
  - **Decidido em 09/11/2026:** o Claude é chamado pelo **Claude Code (`claude -p`) com o login da
    assinatura** (Pro/Max) da aluna. **Sem API paga, sem chave, sem contagem de tokens nem preço**:
    as chamadas contam no limite de uso da assinatura (janela de 5 h e semanal); quando ele acaba, o
    script espera e retoma. A `ANTHROPIC_API_KEY` **não deve estar definida** (com ela, o Claude Code
    cobraria por uso): o código e o `rodar_tudo.py` a retiram do ambiente e conferem com
    `claude auth status` que o login é `claude.ai`. **Não reintroduzir cliente de API paga.**
  - Pronto: gancho `gerador_extra` na variante B (B sem gancho continua idêntica); operador LLM
    (prompt enxuto, leitura e validação da resposta, cache); "LLM falso" (aleatório e perturba);
    testes L1 a L8 (8/8); piloto (`piloto_claude.py`); experimento (`experimento_c.py`); análise
    (`analise_c.py`); `rodar_tudo.py --fase 5 [--claude]`.
  - **Controles rodados** (subconjunto: 15 funções × D = 10 × 15 instâncias): os dois LLMs falsos
    empatam com B (mediana 0,217 e 0,216 contra 0,214; p = 0,74 e 0,12). Ter 20 candidatos a mais,
    sozinho, não muda nada; as cópias com ruído ocupam 54% das avaliações sem melhorar.
  - **Resultado com o Claude** (rodado pela aluna em 10/11/2026, 2.925 chamadas, ~6 h, 0 falhas,
    100% das propostas válidas, 13,7 s por chamada): mediana 0,206 contra 0,214 de B; vence B em
    57% (p = 0,004), o falso "perturba" em 58% (p = 0,001), o "aleatório" em 64% (p = 4 × 10⁻⁶) e A
    em 77%. Ganho modesto (−0,008 na mediana da diferença), melhor que B em 12 de 15 funções
    (maiores ganhos: f53, f09, f46, f05, f20; piora em f01, f07, f24). O RF gastou 67% das
    avaliações em propostas do Claude. Detalhes: `PLANO_POC_I.md`, seção 6.9.
- **Decidido em 10/11/2026:** configuração da variante C **mantida** (soma, Haiku com esforço baixo,
  1 chamada por geração, prompt atual), por ter sido escolhida antes dos resultados e sem ajuste;
  Latin Hypercube na amostra inicial **não testado** (trabalho futuro).
- **Variante C ampliada para D = 5 e 20** (decisão da aluna em 10/11/2026; rodada em 11 e 12/11/2026
  no computador dela: 7.650 chamadas novas, 10.575 ao todo, 0 falhas, ~25 h no total).
  `DIMENSOES_SUBCONJUNTO = [5, 10, 20]` em `protocolo.py`.
- **Fase 6 (comparação final A × B × C) concluída nas três dimensões** (`6. comparacao_final/`,
  12/11/2026), 225 execuções por variante e dimensão:

  | D | A | B | **C** | C vence B (p Holm) | C vence o controle "perturba" | C atinge o final de A com |
  |---|---|---|---|---|---|---|
  | 5 | 0,237 | 0,191 | **0,188** | 58% (0,003) | 62% (p = 0,0002) | 71% do orçamento |
  | 10 | 0,243 | 0,214 | **0,206** | 57% (0,004) | 58% (p = 0,001) | 76% |
  | 20 | 0,263 | 0,249 | **0,243** | 58% (0,035) | 52% (p = 0,85), empate | 77% |

  **Hipótese confirmada no escopo testado**, nas duas formas: C termina melhor que A e B nas três
  dimensões, e alcança a qualidade final de A com 23% a 29% menos avaliações. O ganho sobre B é
  modesto (2% a 4% na mediana) e **só é atribuível ao LLM em D = 5 e 10**: em D = 20, o controle
  "perturba" (cópias com ruído) também vence B e empata com C. Detalhes: `PLANO_POC_I.md`, seção 6.10.
- **Depois:** revisar o relatório, compilar no Overleaf e entregar até 01/12/2026.
- Copiar para o projeto o `5. llm/cache_llm/` completo do computador da aluna (~10.600 respostas; no
  projeto aqui só há as 2.925 de D = 10).
- Ainda em aberto com a orientadora: versão da hipótese e POC II (`PLANO_POC_I.md`, seção 7);
  comunicar as decisões (inclusive a ampliação para D = 5 e 20) e os resultados.

## 3. Mudança importante de rumo (13/10/2026)

A proposta original (PDF entregue no Moodle) previa ZDT/DTLZ, IGD e HV, e deixava o LLM para o
POC II. Na reunião de 13/10/2026, a orientadora pediu:
1. trocar o benchmark pela suíte **bbob-biobj** da plataforma **COCO**;
2. usar os **indicadores do próprio COCO** (delta_HV, alvos, curvas ECDF);
3. trazer **tudo do POC II para o POC I**, inclusive o LLM.

O projeto foi **recomeçado** no bbob-biobj: todos os testes, gráficos e decisões atuais são do
bbob-biobj. O ZDT existe só no histórico do git (commits anteriores a `a9c0550`). Não reintroduzir
ZDT, IGD ou o ponto de referência (1.1, 7.3) na versão atual.

## 4. Protocolo (resumo; fonte da verdade: `2. benchmark/protocolo.py`)

| Item | Valor |
|---|---|
| Suíte | bbob-biobj (COCO), 55 funções de 2 objetivos, 15 grupos de dificuldade, região [−5, 5] |
| Dimensões | D = 5, 10, 20 |
| Repetições | instâncias 1 a 15, uma execução cada; **seed = número da instância** |
| Orçamento | **30 × D** avaliações reais (150, 300, 600) |
| Indicador | delta_HV do COCO (HV da melhor fronteira conhecida − HV obtido; menor é melhor), alvos e ECDF |
| Algoritmo base | NSGA-II em DEAP: população 20; SBX (0,9; eta 20); mutação polinomial (1/D; eta 20); torneio `selTournamentDCD`; sobrevivência `selNSGA2` |
| Amostra inicial | **40** (desde 09/11/2026; era 20) |
| Variante B | Random Forest (**scikit-learn 1.8.0**, 100 árvores, alvos min-max, retreino a cada geração); 100 candidatos por geração; pré-seleção **LCB** (previsão − 1 × desvio entre as árvores) + frente de Pareto e crowding; 20 avaliados |
| Variante C | Claude pelo **Claude Code com a assinatura** (sem API paga) ✅; mantidos em 10/11/2026 ✅: modelo `haiku`, `--effort low`, 1 chamada por geração, 20 propostas **somadas** aos 100 candidatos (120 → RF escolhe 20), prompt com a população (x com 2 casas, objetivos normalizados, não dominadas marcadas; pede 10 refinamentos, 5 lacunas, 5 explorações); escopo ✅: subconjunto de 15 funções (uma por grupo) × D = 5, 10 e 20 (`FUNCOES_SUBCONJUNTO` e `DIMENSOES_SUBCONJUNTO` em `protocolo.py`) |

## 5. Resultados principais até agora

- **Baseline (2.475 execuções, amostra inicial 40):** mediana do delta_HV 0,252 / 0,280 / 0,299
  (D = 5 / 10 / 20), contra 0,384 / 0,594 / 0,727 da busca aleatória; NSGA-II melhor em
  84% / 98% / 100% das execuções; só 19% / 16% / 12% terminam com delta_HV ≤ 0,1. (Com a amostra
  antiga de 20: 0,271 / 0,292 / 0,306 — são os números que aparecem no pitch.)
- **População:** acima de 20 piora (p < 10⁻²⁸); 20 é a escolhida.
- **Amostra inicial:** 40 é um pouco melhor que 20, no NSGA-II puro e na variante B; 11D − 1 é pior na B.
- **Alvos do Random Forest:** min-max × posto não tem vencedor único (posto melhor em D = 5, empate
  em D = 10, min-max melhor em D = 20); mantido o min-max.
- **Variante B (instâncias 1 a 5, amostra 20, experimentos de decisão):** 0,187 / 0,229 / 0,267
  contra 0,252 / 0,274 / 0,284 da A com amostra 20; melhor que A nas três dimensões (p < 10⁻⁵),
  vencendo em 62% a 71% das execuções. Com amostra 40: 0,175 / 0,220 / 0,258.
- **Pré-seleção:** escolher só pela previsão deixa B pior que A (o Random Forest não extrapola e o
  algoritmo para de explorar); o LCB resolve. Um surrogate perfeito (oráculo) daria 0,131 contra
  0,287, o que mostra o espaço para melhorar.
- **Fase 4 (2.475 execuções, amostra 40):** ver "Onde parei". Economia de 20% a 26% das avaliações
  quando B alcança A; Random Forest com tau de Kendall médio 0,61–0,65, crescendo ao longo da
  execução; B leva 37× a 117× mais tempo de computação que A (até ~6 s por execução); a vantagem é
  a mesma nas instâncias de ajuste (1–5) e nas novas (6–15).
- **Fase 5, controles com LLM falso (225 execuções, D = 10):** A 0,243; B 0,214; C com falso
  "perturba" 0,217 (vence B em 49%, p = 0,74); C com falso "aleatório" 0,216 (44%, p = 0,12). O RF
  aproveita 9% das avaliações para vetores aleatórios (às cegas seriam 17%) e 54% para cópias com ruído.
- **Fase 5, com o Claude (225 execuções, D = 10):** C 0,206 contra B 0,214 (vence em 57%, p = 0,004)
  e contra os controles (58% e 64%; p = 0,001 e 4 × 10⁻⁶). **Reprodutível entre máquinas:**
  os controles rodados no computador da aluna dão exatamente os mesmos números que no ambiente do
  Claude, e a variante C refeita só do cache (`--so-cache`) dá os mesmos 225 resultados.
- **Fase 5 em D = 5 e 20:** ver a tabela da seção 2 (C vence B nas três dimensões; vence os controles
  em D = 5 e 10; empata com o "perturba" em D = 20). O RF gasta 47%, 67% e 84% das avaliações nas
  propostas do Claude (D = 5, 10, 20).
- **Testes:** benchmark 4/4, baseline 6/6, variante B 5/5, variante C 8/8.

## 6. Estrutura do repositório

```
POC/POC_I/                      (repositório git; branch main)
├── CONTEXTO_PROJETO.md         ← este arquivo
├── PLANO_POC_I.md              ← plano completo e todas as decisões (substitui o .docx antigo)
├── README.md                   ← visão geral e como rodar
├── requirements.txt            ← versões fixadas (scikit-learn 1.8.0 é essencial)
├── rodar_tudo.py               ← roda todas as etapas na ordem (--rapido, --fase N, --claude, --lista)
├── 1. baseline/                ← variante A
│   ├── nsga2_baseline.py       rodar_nsga2(problema, tam_pop, orcamento, seed, n_inicial, ...)
│   ├── caminho_benchmark.py    acha a pasta do benchmark pelo conteúdo e põe no sys.path
│   ├── testes_baseline.py      T1–T6
│   ├── experimento_baseline.py NSGA-II × busca aleatória, 2.475 execuções + cocopp (B1, B2)
│   ├── experimento_populacao.py, experimento_amostra_inicial.py
│   ├── grafico_*.py            B2, G1, P1, A1
│   └── resultados/             tabelas e gráficos; bbob_finais.csv (amostra 40) e bbob_finais_ini20.csv (amostra 20, usado pela Fase 3)
├── 2. benchmark/               ← o banco de testes, usado por todas as variantes
│   ├── protocolo.py            TODOS os parâmetros do projeto
│   ├── problemas.py            obter_problema_bbob(problema_coco) -> dict(nome, funcao, n_var, limites, coco)
│   ├── coco_utils.py           rodar_no_bbob(otimizador, nome, funcoes, dimensoes, instancias, orcamento, seed) e ler_resultados_finais(pasta)
│   ├── funcoes_bbob.py         as 55 funções e os 15 grupos
│   ├── busca_aleatoria.py      o piso
│   └── testes_benchmark.py     B1–B4
├── 3. surrogate/               ← variante B
│   ├── nsga2_surrogate.py      rodar_nsga2_surrogate(...), SurrogateRF, SurrogateOraculo
│   ├── caminho_projeto.py      acha as pastas do benchmark e do baseline
│   ├── executar.py             rodar_config, ler_variante_a, tabela (Wilcoxon)
│   ├── testes_surrogate.py     S1–S5
│   ├── experimento_preselecao.py, experimento_candidatos.py, experimento_amostra_inicial_b.py, experimento_alvos.py
│   ├── grafico_fase3.py        C1, C2
│   └── resultados/
├── 4. comparacao_ab/           ← Fase 4: A × B × busca aleatória, protocolo completo
│   ├── experimento_ab.py       roda tudo (B em 2 partes paralelas por função, juntadas no fim)
│   ├── analise_ab.py           tabelas, Wilcoxon, economia de avaliações, gráficos E1–E5, cocopp
│   ├── caminho_projeto.py      acha benchmark, baseline e surrogate
│   └── resultados/             ab_resumo.txt, ab_finais.csv, execucoes_ab.csv, surrogate_tau.csv, E1–E5
├── 5. llm/                     ← Fase 5: variante C
│   ├── llm_operador.py         montar_prompt, ler_resposta, ClienteClaudeCode (assinatura), ClienteFalso, CacheRespostas, OperadorLLM
│   ├── testes_llm.py           L1–L8 (L7 usa um `claude` simulado; L8 testa o modo só cache)
│   ├── piloto_claude.py        3 execuções com o Claude (39 chamadas): validade, tempo, limite de uso
│   ├── experimento_c.py        --llm claude | falso-aleatorio | falso-perturba; --escopo; --processos
│   ├── analise_c.py            Wilcoxon contra A e B, por grupo, estatísticas do LLM; gráficos L1, L2
│   ├── cache_llm/              respostas do Claude (.jsonl), para reproduzir sem chamar de novo
│   └── resultados/             c_resumo.txt, c_finais.csv, finais_C_*.csv (delta_HV; a análise lê daqui se não houver exdata/), execucoes_C_*.csv, piloto_claude.txt, L1, L2
├── 6. comparacao_final/        ← Fase 6: A × B × C nas mesmas execuções
│   ├── analise_final.py        monta exdata/ só com o escopo (das Fases 4 e 5), Wilcoxon + Holm, economia, grupos, custo, cocopp
│   ├── caminho_projeto.py      acha as pastas das Fases 4 e 5 e o benchmark
│   └── resultados/             final_resumo.txt, final_finais.csv, F1 (ECDF), F2 (convergência), F3 (grupos), F4 (economia)
└── documentos/
    ├── figuras/                F1_funil_metodo.png/.svg (uma geração do método) e figura_funil.py
    ├── poster/                 scripts e figuras do pôster (funil horizontal, economia, convergência), .pptx
    └── relatorio/              relatório final em LaTeX (modelo IEEE): main.tex, referencias.bib, figuras/
```

Cada pasta tem um `README.md` detalhado (passo a passo, decisões, referências ABNT).

## 7. Como rodar

```bash
pip install -r requirements.txt
cd POC_I
python rodar_tudo.py --rapido    # testes e demonstrações (~2 min; nunca chama o Claude)
python rodar_tudo.py             # reproduz tudo (~5 h); variante C com o Claude refeita do cache (sem chamar)
python rodar_tudo.py --fase 6    # só uma pasta (1 = baseline, 2 = benchmark, 3 = surrogate, 4 = A × B, 5 = LLM, 6 = final)
python rodar_tudo.py --fase 5 --claude   # chama o Claude para o que faltar no cache, e roda o piloto
```

A aluna usa **VS Code no WSL (Linux)**, com `.venv`. Para a Fase 5, o Claude Code precisa estar
instalado e logado **dentro do WSL** (o mesmo terminal que roda os scripts). Rodar sempre pelo terminal, de dentro da pasta
do script (o `rodar_tudo.py` já faz isso), e não pelo botão ▶ do VS Code.

## 8. Detalhes técnicos que já causaram problemas

- **O COCO grava sempre em `exdata/<nome>`**, relativo à pasta onde o script roda, e ignora outros
  caminhos. Por isso cada script roda de dentro da própria pasta. `exdata/` e `ppdata/` não vão
  para o git nem para o zip (são recriados).
- **Pastas com espaço no nome** (`1. baseline`): usar aspas no `cd`. Os scripts acham as pastas
  vizinhas **pelo conteúdo**, não pelo nome (`caminho_benchmark.py`, `caminho_projeto.py`).
- O COCO não aceita listas longas de funções: `coco_utils._compactar` transforma em faixas (`1-55`).
- Os `.info` do COCO arredondam o delta_HV a 2 algarismos: ler os `_hyp.dat` (`ler_resultados_finais`).
- Ao iterar uma `cocoex.Suite`, o problema anterior é liberado: ler tudo o que precisa dentro do laço,
  ou usar `suite.get_problem_by_function_dimension_instance(f, d, i)` mantendo a suíte viva.
- O `cocopp` trata cada pasta de `exdata/` como um algoritmo: para a ECDF, cada variante deve estar
  numa pasta única. Na Fase 4, B roda em partes paralelas **divididas por função** (assim nenhum
  arquivo de dados se repete) e `experimento_ab.py` junta as pastas, renomeando os `.info` e
  trocando o nome do algoritmo neles. Nomes de algoritmo com mais de ~9 caracteres aparecem
  cortados na legenda da ECDF (por isso `A_NSGA2` e `B_NSGA+RF`).
- `selTournamentDCD` exige população múltipla de 4; `n_candidatos` deve ser múltiplo de `tam_pop`.
- A variante B gera candidatos em blocos que repetem exatamente o passo da variante A; com
  `n_candidatos = tam_pop` ela é idêntica à A (teste S1). Não quebrar essa propriedade.
- **Versão do scikit-learn:** o Random Forest muda entre versões. Os números da variante B foram
  gerados com a **1.8.0** (com a 1.9.1, a demonstração da Fase 3 dá 0,159 em vez de 0,225). A
  variante A é idêntica em qualquer versão testada.
- **Amostra inicial mudou de 20 para 40 em 09/11/2026.** Os experimentos de decisão da Fase 3 foram
  feitos com 20 e comparam com a variante A de `1. baseline/resultados/bbob_finais_ini20.csv`
  (`3. surrogate/executar.py`, `CSV_A`). A Fase 4 em diante usa 40 para as duas variantes.
- O ambiente da aluna tem 2 núcleos; experimentos longos usam `multiprocessing.Pool(2)` por configuração.
- **Fase 5 / Claude Code:** o prompt vai pela entrada padrão (stdin), não como argumento. A chamada usa
  `--tools ""`, `--disallowedTools "mcp__*"`, `--system-prompt` curto, `--max-turns 1`,
  `--no-session-persistence` e, se a versão aceitar, `--effort low`, `--safe-mode`,
  `--strict-mcp-config` (as que não forem aceitas são retiradas sozinhas). **Não usar `--bare`**: ele
  ignora o login da assinatura e exige chave de API. Erro com "limit" → espera 15 min e repete.
- `experimento_c.py --llm claude --so-cache` (e `rodar_tudo.py` sem `--claude`) refaz a variante C
  só com o cache (`ClienteSoCache`); se faltar resposta, `FaltaNoCache` interrompe (nunca segue sem o
  LLM em silêncio). Teste L8. A análise lê `resultados/finais_C_*.csv` quando não há `exdata/`.
- O cache da Fase 5 é indexado pelo hash de (cliente, prompt). Como a execução é determinística
  dada a seed e as respostas, rodar de novo reaproveita tudo; o piloto (instância 1) também alimenta
  o experimento. Mudar o prompt invalida o cache (as chamadas são refeitas).

## 9. Como a aluna quer trabalhar (regras de colaboração)

- **Idioma:** português do Brasil, linguagem simples e didática. Explicar conceitos quando pedido.
- **Nada de mudanças silenciosas** no protocolo ou na proposta: toda decisão nova é marcada
  (✅ decidido · ⚠️ proposta a confirmar com a orientadora · ⏳ em aberto).
- Decisões de projeto se tomam **com experimento e evidência** (tabelas, Wilcoxon, gráficos).
- **Citações em ABNT** (autor e ano no texto; lista no fim). Não inventar referências; avisar quando
  um dado bibliográfico foi escrito de memória.
- Manter os READMEs de cada pasta e este arquivo atualizados a cada fase; registrar no git.
- **Uso de IA:** as diretrizes da disciplina exigem declarar o papel da IA no código e no texto.
  O código deste projeto foi desenvolvido com assistência de IA (Claude); isso deve constar no
  relatório final.
- As decisões que dependem da orientadora ficam listadas em `PLANO_POC_I.md`, seção 7.

## 10. Materiais fora do repositório

- **Proposta original (PDF):** `LeticiaRibeiroMiranda.pdf` (entregue no Moodle; previa ZDT/DTLZ e LLM no POC II).
- **Diretrizes da disciplina:** `Disciplinas_POC_e_MSI_Diretrizes_Trabalho_de_Conclusao_de_Curso.pdf`
  (proposta ≤ 10 páginas; pitch em vídeo; pôster; relatório em artigo IEEE).
- **Deck do pitch (14 slides):** https://claude.ai/artifact/UntdbgHDEFoB3mevwEYQat
- **Pôster (Google Slides da aluna):** v3, com as funções do bbob e os próximos passos:
  https://docs.google.com/presentation/d/15o4_foJlTRuURVWhZk0jplurmAJzUgp5DLW7WjF8sxM/edit · v2:
  https://docs.google.com/presentation/d/15uYQV1-2Hs2ij2S7ANJO_c-r7PjYViQIHqkrkQxL3BM/edit
- **Resumo para a orientadora (Claude Docs):** https://claude.ai/artifact/QCRHAh8oZbUAUaB8wcEs3T
- **Revisão da proposta no Claude Docs:** https://claude.ai/code/artifact/b1461c93-c395-4a4b-9405-4638dae553e8
- O antigo `decisoes_projeto_POC_I.docx` foi substituído por `PLANO_POC_I.md` (continua no histórico do git).
