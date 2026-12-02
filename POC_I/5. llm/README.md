# 5. llm — Variante C: NSGA-II + Random Forest + LLM (Claude)

Fase 5 do POC I. A variante C é a variante B (NSGA-II + Random Forest com LCB, 100 candidatos)
com uma mudança: **a cada geração, o Claude propõe 20 candidatos extras**. Eles disputam a
pré-seleção do Random Forest junto com os 100 do cruzamento e da mutação, e só os 20 escolhidos
são avaliados de verdade. É o "o LLM propõe, o surrogate julga" da proposta.

```
variante B:  100 candidatos (cruzamento + mutação) ----------------> RF (LCB) escolhe 20 -> avalia 20
variante C:  100 candidatos (cruzamento + mutação) + 20 do Claude --> RF (LCB) escolhe 20 -> avalia 20
```

O Claude **nunca gasta avaliação real**: ele só sugere. O orçamento (30 × D) continua sendo
contado pelo `ContadorAvaliacoes` da variante A, então a comparação com A e B é justa.

## 1. Como o Claude é chamado: pela sua assinatura, sem custo extra ✅

Decidido em 09/11/2026: o Claude é chamado pelo **Claude Code** (`claude -p`), com o login da
**sua assinatura (Pro/Max)**. Não há chave de API, nem cobrança por uso, nem contagem de tokens.

- As chamadas contam no **mesmo limite de uso do chat** (janela de 5 horas e limite semanal).
  Quando o limite acaba, o script **espera** (de 15 em 15 min, por até 8 h) e continua sozinho.
- A variável `ANTHROPIC_API_KEY` **não pode estar definida**: com ela, o Claude Code cobraria
  por uso em vez de usar a assinatura. Por isso o código a **retira** do ambiente de cada chamada
  (junto com `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_BASE_URL` e as de Bedrock/Vertex/Foundry), e o
  `rodar_tudo.py` faz o mesmo. Você não precisa (nem deve) criar chave nenhuma.
- Antes de começar, o código confere com `claude auth status` que o login é o da assinatura
  (`authMethod = claude.ai`). Se não for, ele para e avisa.
- Deixe os **créditos de uso (usage credits) desligados** na sua conta: assim, ao bater no
  limite, você só espera, nunca paga.

Cada chamada é uma pergunta isolada e leve: modelo `haiku`, `--effort low`, prompt de sistema
curto (no lugar do prompt padrão do Claude Code, que é longo), **nenhuma ferramenta** (o Claude não
lê nem mexe em arquivos), nenhum conector, `--safe-mode` (não carrega CLAUDE.md, skills, plugins,
memória), uma resposta só, nada salvo no histórico, rodando numa pasta temporária vazia. O prompt
vai pela entrada padrão. Se a sua versão do Claude Code não aceitar alguma dessas opções
(`--effort`, `--safe-mode`, `--strict-mcp-config`), ela é retirada sozinha, com aviso.

**Preparar o computador (uma vez):** instale o Claude Code, rode `claude` no terminal e faça
login com a sua conta do Claude. Confira com `claude auth status` (deve aparecer `claude.ai`).
Como você roda o projeto no **WSL**, instale e faça login no Claude Code **dentro do WSL** (no
mesmo terminal do VS Code onde roda os scripts). Confira também que a `ANTHROPIC_API_KEY` não está
no seu `~/.bashrc` (`echo $ANTHROPIC_API_KEY` deve sair vazio); mesmo que esteja, o código a ignora.

## 2. O prompt ✅ (mantido em 10/11/2026)

Pensado para gastar pouco do limite **e** dar boas propostas (exemplo real, D = 10, ~1.900
caracteres):

```
Minimizar f1 e f2 (caixa-preta, avaliação cara). x tem 10 variáveis em [-5, 5].
Soluções avaliadas, por f1 (f normalizado na lista: 0 = melhor; * = não dominada):
f1 f2 | x
*0.000 0.677 | -2.67 -2.69 -2.81 -0.40 -2.10 -4.79 3.38 0.56 1.42 -3.14
*0.070 0.500 | -1.56 -4.30 -3.40 0.27 -3.32 -2.27 2.12 -0.45 -1.78 -0.26
 ... (20 linhas, a população atual)
Proponha 20 x novos, diferentes dos da lista:
- 10 refinando soluções * (passos pequenos nas variáveis que parecem importar);
- 5 entre soluções * vizinhas, para preencher lacunas da frente;
- 5 exploratórios, em regiões ainda não vistas, que possam estender a frente.
Responda só com uma lista JSON de 20 listas de 10 números com 2 casas: [[...],[...]]
```

A configuração (prompt, modelo, frequência, soma) foi fixada **antes** de ver os resultados e
**mantida** em 10/11/2026, sem ajuste: mudar agora, olhando para as mesmas 15 funções, seria
ajustar o método ao teste (e exigiria ~6 h de Claude a cada tentativa).

| Escolha | Por quê |
|---|---|
| x com 2 casas, uma linha por solução, sem rótulos repetidos | economia: 30% menor que a primeira versão, sem perder resolução útil (0,01 em [−5, 5]) |
| objetivos **normalizados** para [0, 1] dentro da lista | no bbob-biobj os valores brutos variam em ordens de grandeza (ex.: 434,9 e −119,4); normalizados, a frente fica legível para o LLM e mais curta |
| frente atual marcada com `*` | o LLM vê direto quais soluções são as boas (não dominadas) |
| três papéis: refinar, preencher lacunas, explorar | diversidade: evita 20 cópias quase iguais e cobre as duas metas do multiobjetivo (convergir e espalhar) |
| resposta como lista JSON pura, 2 casas | a resposta é a parte mais longa; o formato mínimo encurta a resposta |
| não diz qual é a função | o problema continua caixa-preta (e as instâncias do COCO são deslocadas e rotacionadas, então não há "decoreba") |

A resposta é **validada**: aceita a lista pura, `{"solucoes": [...]}`, JSON dentro de
```` ```json ```` ou com texto em volta; se vier cortada, aproveita as listas completas;
descarta vetores com dimensão errada ou números inválidos; corta no limite os valores fora de
[−5, 5] (e conta quantos). Se a chamada falhar mesmo depois de novas tentativas, a geração segue
sem propostas do LLM (igual à variante B) e a falha é contada.

## 3. Configuração da variante C (em `2. benchmark/protocolo.py`, dicionário `LLM`)

| Item | Valor | Status |
|---|---|---|
| Como chamar o Claude | Claude Code com a assinatura, sem chave de API | ✅ 09/11/2026 |
| Modelo | `haiku` (o mais leve; apelido do Claude Code) | ✅ mantido (10/11/2026) |
| Esforço de raciocínio | `low` | ✅ mantido (10/11/2026) |
| Chamadas por geração | 1 | ✅ mantido (10/11/2026) |
| Propostas por chamada | 20 | ✅ mantido (10/11/2026) |
| Exemplos no prompt | 20 (a população atual) | ✅ mantido (10/11/2026) |
| Soma ou substitui | **soma**: 100 + 20 = 120 candidatos | ✅ mantido (10/11/2026) |
| Processos em paralelo | 2 | ✅ mantido (10/11/2026) |
| Escopo | subconjunto: 1 função por grupo (f1, f3, f5, f7, f9, f20, f22, f24, f26, f35, f37, f39, f46, f48, f53), D = 5, 10 e 20, 15 instâncias = 675 execuções, 10.575 chamadas | ✅ D = 10 em 10/11/2026; ampliado para D = 5 e 20 em 11 e 12/11/2026 |

## 4. Por que há dois "LLMs falsos" (controles)

A variante C tem 120 candidatos por geração; a B, 100. Se C ganhar de B, pode ser só por ter
**mais candidatos**. Os controles têm os mesmos 120, mas sem "inteligência":

- **C_Aleat:** os 20 extras são sorteados em [−5, 5].
- **C_Perturb:** os 20 extras são cópias das soluções do prompt com um ruído gaussiano
  (σ = 0,3): uma heurística simples, do tipo que um LLM "preguiçoso" poderia imitar.

Leitura: **o Claude só "ajuda de verdade" se ganhar de B _e_ dos dois controles.**

## 5. Arquivos

| Arquivo | O que faz |
|---|---|
| `llm_operador.py` | prompt, leitura da resposta, cliente do Claude Code, LLM falso, cache, operador; a demonstração (grátis) mostra o prompt |
| `testes_llm.py` | testes L1 a L8 (grátis; 8/8 passam) |
| `experimento_c.py` | roda a variante C: `--llm falso-aleatorio`, `falso-perturba` ou `claude`; `--so-cache` (com `claude`: refaz só com as respostas guardadas, sem chamar o Claude); `--escopo subconjunto` (padrão) ou `completo`; `--processos N` |
| `piloto_claude.py` | 3 execuções com o Claude (39 chamadas) para ver se funciona e estimar tempo e limite de uso |
| `analise_c.py` | tabelas (Wilcoxon contra A e B, por grupo, estatísticas do LLM) e gráficos L1 e L2 |
| `caminho_projeto.py` | acha as outras pastas do projeto |
| `cache_llm/` | as respostas do Claude: `C_Claude_parte1.jsonl` e `C_Claude_parte2.jsonl` (10.545 respostas, D = 5, 10 e 20) e `piloto.jsonl` (39) |

Testes de sanidade (`python testes_llm.py`, ~1 min, todos grátis):

| Teste | O que verifica |
|---|---|
| L1 | um gancho que não propõe nada dá **exatamente** a variante B, e B continua igual à Fase 4 |
| L2 | orçamento exato (30 × D) com o LLM falso em D = 5, 10 e 20 |
| L3 | leitura da resposta em 9 casos (formato certo, ```` ```json ````, texto em volta, fora de [−5, 5], dimensão errada, cortada, lixo) |
| L4 | cache: a 2ª execução não chama o LLM e é idêntica; sem cache, sai outra |
| L5 | uma chamada por geração; resposta inválida não quebra (vira B) |
| L6 | o Random Forest escolhe propostas do LLM falso |
| L7 | chamada pelo Claude Code com um `claude` **simulado**: a `ANTHROPIC_API_KEY` não chega ao Claude, nenhuma ferramenta liberada, limite de uso atingido → espera e repete |
| L8 | modo só cache: com o cache completo, a execução é idêntica; se faltar uma resposta, para com erro (nunca segue em silêncio sem o LLM) |

## 6. Como rodar no seu computador

```
cd "5. llm"
python testes_llm.py                              # 1. testes (grátis)
python piloto_claude.py                           # 2. piloto: 39 chamadas (~5-10 min)
python experimento_c.py --llm claude              # 3. variante C no subconjunto (~25 h, ou minutos do cache)
python analise_c.py                               # 4. tabelas e gráficos
```

Ou, da pasta POC_I: `python rodar_tudo.py --fase 5 --claude`.

**Ampliação para D = 5 e 20 (decidida em 10/11/2026).** O escopo agora é 15 funções × D = 5, 10 e
20 (`DIMENSOES_SUBCONJUNTO` em `protocolo.py`). As respostas de D = 10 já estão no cache, então só
D = 5 (~1.350 chamadas) e D = 20 (~6.300) chamam o Claude:

```
python experimento_c.py --llm claude --dimensoes 5   # 1. D = 5 primeiro (~2 a 3 h): serve de
                                                     #    piloto para o limite de uso
python experimento_c.py --llm claude                 # 2. as três dimensões: D = 5 e 10 saem do
                                                     #    cache; só D = 20 chama o Claude (~17 h)
python experimento_c.py --llm falso-perturba         # 3. controles nas três dimensões (grátis)
python experimento_c.py --llm falso-aleatorio
python analise_c.py                                  # 4. tabelas e gráficos, por dimensão
```

Os CSVs de resultados são **atualizados**, não apagados: rodar só `--dimensoes 5` não perde D = 10, e
uma execução que sai inteira do cache mantém os tempos reais da execução original. A pasta
`exdata/C_Claude` fica só com as dimensões do último comando; o passo 2 a refaz com as três (a
Fase 6 precisa dela). O passo 2 pode ser interrompido e retomado com o mesmo comando.

**Reproduzir sem chamar o Claude:** com a pasta `cache_llm/` completa no projeto,
`python experimento_c.py --llm claude --so-cache` (ou `python rodar_tudo.py`, sem `--claude`) refaz
as 675 execuções (D = 5, 10 e 20) em minutos, com resultado idêntico, sem Claude Code, sem login e sem gastar limite.
Se faltar alguma resposta no cache, ele para com erro. As estatísticas da execução original
(`execucoes_C_Claude.csv`, com os tempos de chamada) não são sobrescritas: as da reprodução vão para
`execucoes_C_Claude_reproducao.csv`.

**No piloto:** anote a % de uso em claude.ai > Configurações > Uso **antes e depois**. A
diferença é o que 39 chamadas consomem; o piloto calcula quanto o experimento inteiro vai
consumir. Se parar no meio (internet, computador desligado), rode o **mesmo comando** de novo:
o que já foi respondido sai do cache, sem chamar o Claude outra vez.

## 7. Resultados (subconjunto: 15 funções × D = 10 × 15 instâncias = 225 execuções)

Controles rodados em 09/11/2026; variante C com o Claude rodada pela aluna em 10/11/2026 (no
computador dela, com a assinatura). Todas pareadas com A e B pelas mesmas seeds
(`python analise_c.py`, `resultados/c_resumo.txt`):

| Variante | Mediana do delta_HV | Vence B em | p (× B) | Avaliações gastas em propostas extras |
|---|---|---|---|---|
| A: NSGA-II | 0,243 | — | — | — |
| B: NSGA-II + RF | 0,214 | — | — | — |
| **C: NSGA-II + RF + Claude** | **0,206** | **57%** | **0,004** | 67% |
| C com falso "perturba" | 0,217 | 49% | 0,74 | 54% |
| C com falso "aleatório" | 0,216 | 44% | 0,12 | 9% |

Claude contra os controles (mesmas execuções): vence o "perturba" em 58% (p = 0,001) e o
"aleatório" em 64% (p = 4 × 10⁻⁶); contra A, vence em 77% (p = 3 × 10⁻¹⁵).

O que isso mostra:

- **O Claude ajuda, e o ganho é dele:** C é melhor que B (p = 0,004) e que os dois controles, que
  têm os mesmos 120 candidatos; os controles empatam com B. Então o ganho não vem de ter mais
  candidatos, e sim do que o Claude propõe. As três comparações continuam significativas com a
  correção de Holm para comparações múltiplas.
- **O ganho é modesto:** a mediana da diferença para B é −0,008 (cerca de 4% do delta_HV de B). O
  surrogate deu o salto maior (A → B: −0,029 em D = 10); o Claude soma um ganho menor por cima.
- **Por grupo (gráfico L1):** C tem mediana melhor que B em 12 das 15 funções. Os maiores ganhos são
  em f53 (fracamente estruturada × 2; −40%), f09, f46 (multimodal × 2; −18%, vence em 73%), f05 e
  f20. Piora em f01, f07 e f24; f07 e f24 combinam um objetivo multimodal com um separável ou
  moderado, onde o surrogate sozinho também não tinha ajudado na Fase 4.
- **O RF aproveita as propostas do Claude:** 67% das avaliações reais foram gastas nelas, mais que
  nas cópias com ruído (54%), e elas trouxeram ganho, ao contrário das cópias.
- **Funcionamento:** 2.925 chamadas, nenhuma falha, 100% das propostas válidas (só 2 corrigidas),
  13,7 s por chamada, ~6 h com 2 processos, sem custo extra (assinatura). 213 chamadas vieram do
  cache (piloto e uma execução interrompida e retomada).
- **Mesmo resultado em todas as instâncias:** vence B em 57% nas instâncias 1 a 5 e em 57% nas 6 a 15.
- **Reprodutível (verificado em 10/11/2026):** os dois controles, rodados de novo no computador da
  aluna, deram exatamente os mesmos delta_HV que no ambiente do Claude (diferença zero nas 225
  execuções, com tempos de execução diferentes); e a variante C com o Claude, refeita no ambiente do
  Claude só com o cache da aluna (`--so-cache`, 2.925 respostas, sem chamar o Claude), deu os mesmos
  225 resultados (diferença máxima 5 × 10⁻⁷, arredondamento do CSV antigo).
- **Limites:** 15 funções (uma por grupo); um modelo (Haiku 5.5), um prompt e uma configuração,
  sem ajuste. As outras dimensões estão logo abaixo; a economia de avaliações e a ECDF do COCO
  estão na Fase 6.

Piloto (`resultados/piloto_claude.txt`): 39 chamadas, 100% válidas, 14,8 s por chamada; o RF
escolheu 62% das propostas. Gráficos: `resultados/L1_grupos_c.png` (mediana relativa a B, por
grupo) e `resultados/L2_propostas_c.png` (fração das avaliações gastas em propostas do "LLM").

Os resultados de cada variante C estão também em `resultados/finais_<nome>.csv`, para a análise
funcionar sem a pasta `exdata/` (que não vai no zip nem no git).

**Variante C em D = 5, 10 e 20** (controles rodados em 10/11/2026; Claude em D = 5 e 20 rodado pela
aluna em 11 e 12/11/2026, 7.650 chamadas, 0 falhas; mesmas seeds):

| D | B | **C (Claude)** | falso "perturba" | falso "aleatório" | C vence B | C vence o "perturba" | C vence o "aleatório" | Avaliações nas propostas do Claude |
|---|---|---|---|---|---|---|---|---|
| 5 | 0,191 | **0,188** | 0,199 | 0,187 | 58% (p = 0,003) | **62% (p = 0,0002)** | 57% (p = 0,001) | 47% |
| 10 | 0,214 | **0,206** | 0,217 | 0,216 | 57% (p = 0,004) | **58% (p = 0,001)** | 64% (p = 4 × 10⁻⁶) | 67% |
| 20 | 0,249 | 0,243 | **0,230** | 0,251 | 58% (p = 0,035) | 52% (p = 0,85) | 59% (p = 0,017) | 84% |

- **D = 5 e 10:** C vence B e os dois controles; o ganho é do Claude, não do número de candidatos.
- **D = 20:** C vence B, mas o controle "perturba" também vence B (55%, p = 0,005) e empata com C. Com
  20 variáveis, explorar perto das boas soluções já basta; o Claude não acrescenta nada a isso.
- O Random Forest gasta cada vez mais avaliações nas propostas do Claude conforme a dimensão sobe
  (47% → 67% → 84%), mas em D = 20 isso não vira ganho extra.
- Comparação completa com A e B, economia de avaliações e ECDF: `6. comparacao_final/README.md`.

## 8. Situação

- [x] Piloto e variante C com o Claude no subconjunto (10/11/2026).
- [x] Configuração da variante C mantida (10/11/2026): escolhida antes dos resultados, sem ajuste.
- [x] Variante C ampliada para D = 5 e 20 (11 e 12/11/2026; 7.650 chamadas, 0 falhas).
- [x] Fase 6: comparação final A × B × C nas três dimensões (`6. comparacao_final/`).
- [x] Pasta `cache_llm/` completa no projeto (10.545 respostas, D = 5, 10 e 20, mais as 39 do piloto); reprodução só do cache conferida em D = 10.
- [x] Resultados levados ao relatório final e ao pôster.

**Fase concluída.**
