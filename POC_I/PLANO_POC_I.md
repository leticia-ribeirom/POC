# Plano do POC I — Algoritmos evolutivos multiobjetivo mais eficientes com modelo substituto e LLM

**Aluna:** Leticia Ribeiro Miranda · **Orientadora:** Profa. Gisele Lobo Pappa · DCC/UFMG · 2º semestre de 2026
**Última atualização:** 27/11/2026 (Fases 1 a 6 concluídas; pôster pronto e apresentado; relatório final em preparação)

> Este plano **substitui o documento `decisoes_projeto_POC_I.docx`**. Todas as decisões daquele
> documento estão aqui, junto com as tomadas depois dele (Fases 3 a 5 e decisões de 09/11/2026).
> Legenda usada em todo o plano: ✅ decidido · ⚠️ proposta ou provisório, a confirmar com a
> orientadora · ⏳ em aberto (ainda não há dados para decidir).

---

## Sumário

1. [O projeto em uma página](#1-o-projeto-em-uma-página)
2. [O que mudou em relação à proposta original](#2-o-que-mudou-em-relação-à-proposta-original)
3. [Protocolo experimental (vale para as três variantes)](#3-protocolo-experimental-vale-para-as-três-variantes)
4. [Fases do projeto](#4-fases-do-projeto)
5. [Cronograma](#5-cronograma)
6. [Decisões tomadas e evidências](#6-decisões-tomadas-e-evidências)
7. [Pontos para confirmar com a orientadora](#7-pontos-para-confirmar-com-a-orientadora)
8. [Riscos e plano B](#8-riscos-e-plano-b)
9. [Entregas da disciplina](#9-entregas-da-disciplina)
10. [Referências](#10-referências)

---

## 1. O projeto em uma página

**Problema.** Em muitos problemas reais (ajuste de hiperparâmetros, engenharia, escalonamento),
avaliar uma solução leva horas. O NSGA-II clássico usa cerca de 25 mil avaliações (população 100
× 250 gerações): com uma hora cada, quase três anos de otimização.

**Pergunta de pesquisa.** Um algoritmo evolutivo multiobjetivo que combine um modelo substituto
(para pré-selecionar candidatos) com um LLM (para gerar candidatos) converge para soluções
melhores com menos avaliações reais do que um algoritmo evolutivo clássico e do que um algoritmo
assistido só por surrogate?

**O método: "o LLM propõe, o surrogate julga".** Gerar candidatos é barato; avaliar é caro. Em
cada geração, o algoritmo gera muitos candidatos (cruzamento, mutação e LLM), um Random Forest
estima a qualidade de cada um, e só os 20 mais promissores recebem avaliação real
(figura: `documentos/figuras/F1_funil_metodo.png`).

**Hipótese** ✅ (versão usada nos slides do pitch):

> Combinar LLM (gerando candidatos) e surrogate (filtrando candidatos) permite atingir os mesmos
> níveis de qualidade da aproximação da fronteira de Pareto com menos avaliações reais, ou uma
> qualidade melhor com o mesmo orçamento, do que o NSGA-II puro e o NSGA-II + surrogate, segundo
> os indicadores da plataforma COCO.

⚠️ Versão mais curta em discussão (só a primeira metade, que casa com as curvas ECDF): "Combinar
LLM (gerando candidatos) e surrogate (filtrando candidatos) permite atingir a mesma qualidade da
aproximação da fronteira de Pareto com menos avaliações reais do que o NSGA-II puro e o
NSGA-II + surrogate, segundo os indicadores da plataforma COCO."

**Objetivo geral** ✅

> Desenvolver e avaliar, de forma incremental, três variantes (NSGA-II clássico; NSGA-II +
> surrogate; NSGA-II + surrogate + LLM) sob um orçamento restrito de avaliações reais, na suíte
> bbob-biobj da plataforma COCO.

**As três variantes** (mesmo orçamento e mesmas seeds; A × B mede o efeito do surrogate, B × C mede
o efeito do LLM):

| Variante | O que é | Situação |
|---|---|---|
| **A** | NSGA-II puro: 20 filhos por geração, todos avaliados | ✅ pronta e validada |
| **B** | NSGA-II + Random Forest: 100 candidatos, o modelo escolhe 20 | ✅ pronta, testada e comparada com A (Fase 4) |
| **C** | NSGA-II + Random Forest + LLM (o Claude, pelo Claude Code com a assinatura): o LLM também propõe candidatos | ✅ rodada no subconjunto (Fase 5, D = 5, 10 e 20): melhor que A e B nas três dimensões; ganho atribuível ao LLM em D = 5 e 10 |

**Objetivos específicos do POC I** (desde 13/10/2026, tudo o que era do POC II entrou no POC I):

| Objetivo | Situação |
|---|---|
| Delimitar a proposta frente ao LLM-SAEA e ao PartEvo | ✅ feito (proposta e pitch) |
| Implementar o NSGA-II puro em Python/DEAP e integrá-lo à plataforma COCO | ✅ feito |
| Implementar um surrogate Random Forest com uma estratégia de pré-seleção | ✅ feito |
| Integrar o LLM como operador de geração, atuando antes do filtro do surrogate | ✅ Fase 5 |
| Rodar os experimentos nas 55 funções do bbob-biobj, D = 5, 10 e 20, orçamento restrito | ✅ A e B nas 55 funções (Fase 4) · ✅ C no subconjunto de 15 funções, D = 5, 10 e 20 (Fase 5) |
| Comparar estatisticamente as três variantes (indicadores do COCO, tempo, chamadas ao LLM) | ✅ A × B (Fase 4) · ✅ A × B × C (Fase 6, subconjunto, D = 5, 10 e 20) |
| Entregar vídeo pitch, pôster e relatório final (artigo IEEE) | ✅ pitch · ✅ pôster (apresentado em 27/11/2026) · ⏳ relatório (entrega até 01/12/2026) |

**POC II:** escopo a discutir com a orientadora depois do POC I. ⚠️ Proposta (a que está no pôster, a confirmar):
comparar com o estado da arte (otimização bayesiana multiobjetivo e evolutivos clássicos assistidos por
surrogate); alocação adaptativa dos candidatos entre LLM, cruzamento e perturbação; contexto do problema
no prompt (significado das variáveis) em problemas reais; propostas em subespaço ou por direções para
dimensão alta (D = 20 e acima); aplicações reais com avaliações caras.

**Diferencial em relação aos trabalhos mais próximos** (não é uma alegação de ineditismo):

| Trabalho | O que o LLM faz | O que evolui |
|---|---|---|
| LLM-SAEA (XIE et al., 2025) | controla: escolhe qual surrogate e qual critério de amostragem usar | soluções |
| PartEvo (HU; ZHANG, 2026) | escreve e evolui algoritmos (nichamento no espaço de embeddings) | programas |
| **Este trabalho** | **gera as próprias soluções; o surrogate filtra antes da avaliação real** | **soluções** |

---

## 2. O que mudou em relação à proposta original

Reunião de **13/10/2026** com a orientadora. O projeto recomeçou a partir dessas mudanças: todos
os testes, gráficos e decisões foram refeitos no bbob-biobj.

| Item | Proposta original / antes da reunião | Agora |
|---|---|---|
| Escopo do POC I | baseline + surrogate e teste de sanidade; LLM no POC II | **as três variantes, inclusive o LLM**, e os experimentos completos |
| Benchmark | ZDT/DTLZ (na prática, ZDT1) | **bbob-biobj** da plataforma COCO (55 funções) |
| Dimensões | 10 variáveis | **5, 10 e 20 variáveis** |
| Indicadores | IGD e HV com ponto de referência (1.1, 7.3) | **indicadores do COCO**: delta_HV e avaliações até os alvos (curvas ECDF) |
| Repetições | seeds 1 a 10 | **instâncias 1 a 15** do COCO, uma execução por instância |
| Orçamento | 300 avaliações | **30 × D**: 150, 300 e 600 avaliações ✅ |
| População | 20 (testada no ZDT1) | **20**, testada e decidida no próprio bbob-biobj ✅ |
| Candidatos da variante B | 100 por geração | 100, 200 e 500 comparados → **100** ✅ |
| Amostra inicial | 20 (igual à população) | **40** em todas as variantes ✅ |
| LLM | a definir | **Claude (Anthropic)**, chamado pelo **Claude Code com a assinatura** da aluna, sem API paga ✅ |
| Validação do código | ZDT1 (fronteira conhecida) e comparação com o pymoo | **no próprio bbob-biobj**, contra a referência do COCO |

O ZDT saiu da versão atual do código e fica só no histórico do git.

---

## 3. Protocolo experimental (vale para as três variantes)

Tudo está em `2. benchmark/protocolo.py`. É o que torna a comparação justa: as três variantes
usam exatamente os mesmos valores.

### 3.1 Benchmark

| Item | Valor | Status |
|---|---|---|
| Plataforma | COCO, *COmparing Continuous Optimizers* (HANSEN et al., 2021) | ✅ |
| Suíte | **bbob-biobj** (TUŠAR et al., 2016) | ✅ |
| Funções | **todas as 55**, cada uma com 2 objetivos a minimizar | ✅ |
| Região de busca | [−5, 5] em cada variável | ✅ |
| Fronteira de Pareto verdadeira | **desconhecida** na maioria das funções (por isso o IGD saiu) | — |

Cada função do bbob-biobj junta duas funções da suíte bbob de um objetivo, escolhidas entre 10
(Sphere, Elipsoide separável, Setor atrativo, Rosenbrock, Crista afiada, Soma de potências,
Rastrigin, Schaffer F7, Schwefel, Gallagher 101). Elas formam **15 grupos de dificuldade**
(separável, moderada, mal-condicionada, multimodal e fracamente estruturada, combinadas duas a
duas). Tabela completa: `2. benchmark/resultados/funcoes_bbob_biobj.csv`.

**Por que o bbob-biobj:**
- mais recente e muito mais variado que o ZDT (2016 × 2000; 55 funções em 15 grupos × 5 problemas contínuos do ZDT);
- comparável: o COCO tem arquivo público de resultados de outros algoritmos;
- sem "decoreba" do LLM: as instâncias são deslocadas e rotacionadas, então o LLM não tem como ter visto a resposta no treinamento (risco que existia no ZDT).

**Por que não a bbob-biobj-ext (92 funções, mais nova):** a original é a mais usada, tem arquivo
público e suporte completo no `cocopp`, inclusive o algoritmo de referência "best 2016". Na versão
instalada do `cocopp` (2.x), a referência da extensão ainda não está disponível.

### 3.2 Cenário experimental

| Item | Valor | Status |
|---|---|---|
| Dimensões (D) | **5, 10 e 20** | ✅ |
| Repetições | **instâncias 1 a 15**, uma execução por instância | ✅ |
| Seed do algoritmo | o número da instância (igual para todas as variantes e funções) | ✅ |
| Orçamento | **30 × D** avaliações reais: **150** (D = 5), **300** (D = 10), **600** (D = 20) | ✅ (09/11/2026) |
| Total | 55 funções × 3 dimensões × 15 instâncias = **2.475 execuções** por configuração | — |
| Piso | busca aleatória com o mesmo orçamento | ✅ |

**Justificativa do orçamento (✅ decidido em 09/11/2026).** A literatura de otimização cara testa algoritmos com
algumas centenas de avaliações para cerca de 10 variáveis (KNOWLES, 2006; CHUGH et al., 2018;
LI et al., 2023). O COCO expressa o orçamento por variável; 30 × D mantém 300 em D = 10 e deixa o
problema "igualmente caro" nas três dimensões. É também o regime em que o surrogate faz diferença:
com orçamento grande, o NSGA-II puro já chega perto da referência sozinho (teste T1). Mudar o
orçamento exigiria refazer todos os experimentos.

### 3.3 Indicadores: os da plataforma COCO

Os algoritmos não calculam a qualidade: o **observador do COCO** registra cada avaliação e o
**`cocopp`** gera a análise (BROCKHOFF et al., 2016).

1. **delta_HV:** o COCO guarda todas as soluções não dominadas avaliadas, normaliza os objetivos
   pelos pontos ideal e nadir e mede a diferença entre o hipervolume de referência (a melhor
   aproximação conhecida da fronteira) e o hipervolume obtido. **Menor é melhor**; 0 = alcançou a
   referência; negativo = superou a referência (muito improvável com 30 × D).
2. **Avaliações até os alvos:** o COCO define 58 alvos de delta_HV e mede quantas avaliações cada
   algoritmo precisa para atingir cada um.
3. **Curvas ECDF:** a fração de alvos atingidos a cada número de avaliações, comparada com o
   "best 2016" (o melhor desempenho conhecido no arquivo do COCO).

**Por que esses indicadores:** medem exatamente a pergunta de pesquisa, que é convergir com menos
avaliações reais.

**Estatística:** teste de Wilcoxon pareado (mesma função, dimensão e instância) entre variantes, com
correção de Holm nas três comparações principais (B × A, C × B, C × A) de cada dimensão (WILCOXON, 1945;
HOLM, 1979); mediana do delta_HV final por dimensão e por grupo de funções.

### 3.4 Configuração comum do algoritmo

| Parâmetro | Valor | Status / origem |
|---|---|---|
| Algoritmo | NSGA-II (DEB et al., 2002) em Python com DEAP (FORTIN et al., 2012) | ✅ |
| População | **20** | ✅ decidida no bbob-biobj (seção 6.1) |
| Amostra inicial | **40** (as 20 melhores formam a população inicial) | ✅ seção 6.2 (desde 09/11/2026; era 20) |
| Seleção de pais | torneio binário (`selTournamentDCD`) | ✅ NSGA-II |
| Cruzamento | SBX, probabilidade 0,9, eta 20 | ✅ DEB et al. (2002) |
| Mutação | polinomial, probabilidade 1/D por variável, eta 20 | ✅ DEB et al. (2002) |
| Sobrevivência | `selNSGA2` (frente de Pareto + crowding distance), elitista | ✅ NSGA-II |
| Parada | quando o orçamento acaba; a última geração avalia só os filhos que cabem | ✅ |
| Gerações | consequência do orçamento: 5 + 1 parcial (D = 5), 13 (D = 10), 28 (D = 20) | — |

### 3.5 Configuração específica da variante B

| Parâmetro | Valor | Status |
|---|---|---|
| Modelo | Random Forest (BREIMAN, 2001), scikit-learn **1.8.0**, **100 árvores**, um modelo para os dois objetivos | ✅ valor padrão, não ajustado (seção 6.5) |
| Alvos do modelo | objetivos normalizados para [0, 1] pelo mínimo e máximo do arquivo (min-max) | ✅ comparado com o posto nas três dimensões (seção 6.5) |
| Treino | **retreinado a cada geração** com todas as avaliações reais feitas até ali | ✅ opção mais simples e mais atualizada, não ajustada (seção 6.5) |
| Candidatos por geração | **100** (5 blocos de 20, gerados como na variante A) | ✅ seção 6.3 |
| Pré-seleção | **LCB**: previsão − 1 × incerteza (desvio entre as árvores), depois frente de Pareto + crowding | ✅ seção 6.4 (sondagem em D = 10) |
| Avaliados de verdade por geração | 20 (igual à variante A) | ✅ |
| Amostragem da amostra inicial | sorteio uniforme (como na variante A); sugestão: Latin Hypercube | ⏳ sugestão não testada (decidido em 10/11/2026 não testar no POC I: exigiria refazer A, B e C, inclusive ~6 h de Claude, para um efeito provavelmente pequeno com 40 pontos; fica como trabalho futuro) |

### 3.6 Configuração específica da variante C (Fase 5)

Em `2. benchmark/protocolo.py` (dicionário `LLM`) e `5. llm/README.md`.

| Item | Valor | Status |
|---|---|---|
| LLM | **Claude (Anthropic)** | ✅ 13/10/2026 |
| Como chamar | **Claude Code (`claude -p`) com o login da assinatura** (Pro/Max) da aluna: sem chave de API, sem cobrança por uso; as chamadas contam no limite de uso da assinatura (o script espera quando ele acaba). A `ANTHROPIC_API_KEY` é retirada do ambiente de toda chamada, para nunca haver cobrança por uso | ✅ 09/11/2026 (substitui a API paga) |
| Papel do LLM | segunda fonte de candidatos, ao lado de cruzamento e mutação; passa pelo mesmo filtro LCB do Random Forest | ✅ |
| Soma ou substitui | **soma**: 100 do cruzamento + 20 do LLM = 120 candidatos, 20 avaliados | ✅ 10/11/2026: mantido como no experimento (escolhido antes dos resultados, sem ajuste); os controles com LLM falso também têm 120 candidatos e empatam com B, então ter mais candidatos não explica o ganho (seção 6.9) |
| Modelo | `haiku` (o mais leve do Claude Code), `--effort low` | ✅ 10/11/2026: mantido como no experimento (escolhido antes dos resultados, sem ajuste); o modelo mais simples e leve já supera B e os controles; um modelo maior (Sonnet, Opus) fica como trabalho futuro |
| Frequência | 1 chamada por geração, pedindo 20 propostas | ✅ 10/11/2026: mantido como no experimento (escolhido antes dos resultados, sem ajuste); o RF já gasta 67% das avaliações nas propostas, então não falta proposta |
| Prompt | as 20 soluções da população (x com 2 casas; objetivos normalizados para [0, 1]; não dominadas marcadas); pede 10 refinamentos, 5 preenchimentos de lacunas e 5 explorações, em lista JSON | ✅ 10/11/2026: mantido como no experimento (escolhido antes dos resultados, sem ajuste); funcionou na primeira versão (100% das respostas válidas). Mudar o prompt olhando para as mesmas 15 funções seria ajustá-lo ao teste. Ablação possível (opcional, trabalho futuro): o mesmo prompt sem a divisão 10/5/5 (exemplo em `5. llm/README.md`) |
| Chamada | sem ferramentas, sem conectores, `--safe-mode`, prompt de sistema curto, uma resposta, nada salvo, pasta vazia | ✅ |
| Validação | resposta lida em vários formatos; dimensão errada descartada; fora de [−5, 5] cortado; falha → a geração segue como B | ✅ (teste L3, L5) |
| Reprodutibilidade | cache das respostas (`cache_llm/`), indexado pelo prompt; `--so-cache` refaz a variante C sem chamar o Claude | ✅ (testes L4 e L8) |
| Controles | dois "LLMs falsos" com os mesmos 120 candidatos: aleatório e cópias com ruído (σ = 0,3) | ✅ |
| Escopo | subconjunto: 1 função por grupo (f1, f3, f5, f7, f9, f20, f22, f24, f26, f35, f37, f39, f46, f48, f53) × **D = 5, 10 e 20** × 15 instâncias = 675 execuções (~10.600 chamadas: 1.350 + 2.925 + 6.300) | ✅ 10/11/2026: **ampliado de D = 10 para D = 5, 10 e 20** (decisão da aluna, a comunicar à orientadora), para ver se o efeito do LLM depende da dimensão; as 55 funções (~39.000 chamadas) não cabem no prazo. D = 5, 10 e 20 rodados (12/11/2026) |

## 4. Fases do projeto

| Fase | Pasta | O que é | Situação |
|---|---|---|---|
| 1. Baseline | `1. baseline/` | variante A no bbob-biobj; testes; população e amostra inicial | ✅ concluída |
| 2. Benchmark | `2. benchmark/` | bbob-biobj, protocolo, COCO, busca aleatória | ✅ concluída |
| 3. Surrogate | `3. surrogate/` | variante B; testes; pré-seleção, candidatos, amostra inicial | ✅ concluída (20/10/2026) |
| 4. A × B | `4. comparacao_ab/` | comparação completa nas 15 instâncias, ECDF | ✅ concluída (09/11/2026) |
| 5. LLM | `5. llm/` | variante C; testes; controles; piloto e experimento com o Claude | ✅ concluída (D = 10 em 10/11; D = 5 e 20 em 12/11/2026) |
| 6. A × B × C | `6. comparacao_final/` | comparação final, ECDF, economia de avaliações e custo | ✅ concluída em D = 5, 10 e 20 (12/11/2026) |
| 7. Entregas | `documentos/` | pôster e relatório (artigo IEEE) | pitch ✅ · pôster ✅ · relatório ⏳ |

### Fase 1 — Baseline ✅

- NSGA-II em DEAP, com `ContadorAvaliacoes` (conta e bloqueia avaliações além do orçamento e guarda o arquivo (x, f(x))).
- Testes de correção T1 a T6 no próprio bbob-biobj (6/6 passam).
- 2.475 execuções do NSGA-II e da busca aleatória; análise do COCO (ECDF).
- Experimentos de decisão: população (8 a 100) e amostra inicial (20, 40, 11D − 1).
- Gráficos: B1 (ECDF), B2 (convergência), G1 (por grupo), P1 (população), A1 (amostra inicial), T1 (validação).

### Fase 2 — Benchmark ✅

- Suíte, protocolo, ligação com o COCO (`coco_utils.py`), tabela das 55 funções, busca aleatória.
- Testes B1 a B4 (4/4 passam).

### Fase 3 — Surrogate (variante B) ✅

- Variante B implementada (`nsga2_surrogate.py`), com `SurrogateRF` e `SurrogateOraculo`.
- Testes S1 a S5 (5/5 passam).
- Decisões por experimento: pré-seleção (LCB), candidatos (100), amostra inicial (40), alvos do modelo (min-max).
- Gráficos C1 (candidatos) e C2 (amostra inicial).

### Fase 4 — Comparação A × B ✅

Concluída em 09/11/2026 (`4. comparacao_ab/`, resultados na seção 6.8).

- A, B e busca aleatória nas **2.475 execuções** cada (55 funções × D = 5, 10, 20 × instâncias 1 a 15),
  com a configuração final (amostra inicial 40; B com LCB e 100 candidatos), mesmas seeds.
- A variante B rodou em duas partes paralelas, divididas por função, e as pastas do COCO foram
  juntadas numa só para o `cocopp` (~1 h no total com 2 núcleos).
- Análise: curvas ECDF do COCO (E1), convergência (E2), grupos de funções (E3), economia de
  avaliações (E4), qualidade do Random Forest (E5), Wilcoxon pareado, tempo de execução.
- Verificação metodológica: a vantagem de B é a mesma nas instâncias de ajuste (1 a 5) e nas novas
  (6 a 15), então as decisões da Fase 3 não ficaram "sob medida".
- **Resposta:** o surrogate ajuda (seção 6.8). Com isso, o trabalho já está completo sobre o surrogate,
  mesmo que o LLM atrase.

### Fase 5 — LLM (variante C) ✅

Concluída em 12/11/2026 (`5. llm/`, resultados na seção 6.9): D = 10 em 10/11; D = 5 e 20 em 11 e 12/11.

1. ✅ **Desenho do encaixe:** gancho `gerador_extra` na variante B (`3. surrogate/nsga2_surrogate.py`),
   compatível com o que já existia (sem gancho, B é idêntica: demonstração 0,139, S1 a S5 passam,
   teste L1). O LLM **soma** 20 candidatos aos 100; todos passam pelo mesmo filtro LCB.
2. ✅ **"LLM falso"** (`ClienteFalso`): modos aleatório, perturba (cópias com ruído) e inválido.
3. ✅ **Prompt** curto e informativo (seção 3.6) e **validação** da resposta.
4. ✅ **Como chamar o Claude:** pelo Claude Code com a assinatura da aluna, sem API paga (decisão de
   09/11/2026). Modelo `haiku`, esforço baixo, 1 chamada por geração (mantidos em 10/11/2026).
5. ✅ **Testes de sanidade** L1 a L8 (seção 6.6): 8/8, inclusive um `claude` simulado que confirma
   que a `ANTHROPIC_API_KEY` nunca chega ao Claude Code.
6. ✅ **Controles** com LLM falso no subconjunto (225 execuções cada): empatam com B (seção 6.9).
7. ✅ **Piloto com o Claude** (`piloto_claude.py`, 39 chamadas): 100% válidas, 14,8 s por chamada.
8. ✅ **Escopo:** rodado o subconjunto (15 funções × D = 10). Em 10/11/2026, ampliado para D = 5 e 20
   nas mesmas funções (seção 3.6).
9. ✅ **Variante C com o Claude em D = 10** (2.925 chamadas, ~6 h, sem falhas) e análise: C é melhor que B e que os controles (seção 6.9).
10. ✅ **D = 5 e 20 com o Claude** (7.650 chamadas, ~19 h, 0 falhas, no computador da aluna) e os
   controles nessas dimensões; `analise_c.py` e `analise_final.py` refeitos (seções 6.9 e 6.10).

### Fase 6 — Comparação final A × B × C ✅

Concluída em 10/11/2026 (D = 10) e refeita em 12/11/2026 com D = 5, 10 e 20 (`6. comparacao_final/`,
resultados na seção 6.10).
Não roda nada novo: lê os dados do COCO das Fases 4 e 5.

1. ✅ ECDF do COCO com as três variantes e a busca aleatória (F1).
2. ✅ Mediana do delta_HV por grupo; Wilcoxon pareado A × B, B × C e A × C, com correção de Holm.
3. ✅ Economia de avaliações: em que avaliação C (e B) atinge a qualidade final de A (e de B) (F4).
4. ✅ Convergência ao longo do orçamento (F2) e A, B, C por grupo de funções (F3).
5. ✅ **Custo:** tempo por execução e chamadas ao LLM (sem gasto em dinheiro).
6. ✅ Discussão inicial de onde o LLM ajuda (no README da pasta; aprofundar no relatório).
7. ✅ Refeita com D = 5, 10 e 20 (o script lê o escopo de `protocolo.py`).

### Fase 7 — Entregas ⏳

- ✅ **Pôster** (60 × 90 cm, modelo do DCC; `documentos/poster/`): versões no Google Slides da aluna
  (v2 e v3, a v3 com as funções do bbob e os próximos passos). Apresentado em 27/11/2026.
- ⏳ **Relatório final** em artigo no modelo IEEE (LaTeX, `documentos/relatorio/`, para o Overleaf).
  Entrega em PDF no Moodle até **01/12/2026**, com cópia para a orientadora. O texto gerado com
  ajuda de IA é um rascunho: a aluna revisa e reescreve com as próprias palavras, e o papel da IA
  fica declarado no relatório (seção 9).

---

## 5. Cronograma

Semanas do semestre, conforme o cronograma atualizado no pitch. As datas exatas das entregas são
divulgadas no Moodle da disciplina.

| Semanas | Atividade | Situação |
|---|---|---|
| 01–02 | Revisão do estado da arte; delimitação frente ao LLM-SAEA e ao PartEvo | ✅ |
| 03–04 | Definição do benchmark e do orçamento | ✅ (refeito em 13/10 para o bbob-biobj) |
| 05 | Submissão da proposta no Moodle | ✅ |
| 06–08 | Baseline: NSGA-II em DEAP | ✅ |
| 09–10 | Random Forest (variante B) e comparação A × B | ✅ (Fases 3 e 4) |
| 11–12 | LLM (Claude pelo Claude Code com a assinatura), testado antes com um LLM simulado | ✅ Fase 5 (subconjunto, D = 5, 10 e 20) |
| 13 | Vídeo pitch de acompanhamento parcial | ✅ deck de 14 slides pronto |
| 14–15 | A × B × C: curvas ECDF, estatística, tempo e chamadas ao LLM; pôster | ✅ Fase 6 · ✅ pôster (entregue para impressão até 23/11) |
| 16 | Apresentação do pôster (27/11/2026) e entrega do relatório final (até 01/12/2026) | ✅ pôster · ⏳ relatório |

**Proteção de escopo:** as Fases 1 a 4 já respondem se o surrogate ajuda. Se o tempo apertar, o
trabalho fica completo sobre o surrogate, e o LLM entra como resultado parcial ou num subconjunto
de funções.

---

## 6. Decisões tomadas e evidências

Todas as decisões abaixo foram tomadas com experimentos no bbob-biobj. Mediana do delta_HV final
(menor é melhor).

### 6.1 População: 20 ✅

Populações de 8 a 100, 2.475 execuções cada (`1. baseline/experimento_populacao.py`, gráfico P1):

| D | Orçamento | pop 8 | pop 12 | **pop 20** | pop 40 | pop 60 | pop 100 |
|---|---|---|---|---|---|---|---|
| 5 | 150 | **0.238** | 0.245 | 0.271 | 0.330 | 0.358 | 0.385 |
| 10 | 300 | 0.303 | 0.298 | **0.292** | 0.366 | 0.438 | 0.523 |
| 20 | 600 | 0.362 | 0.332 | **0.306** | 0.350 | 0.407 | 0.525 |

- Populações maiores (40, 60, 100) são piores em todas as dimensões (Wilcoxon pareado, p < 10⁻²⁸): com orçamento fixo, população maior deixa menos gerações (com 100, só 2 gerações em D = 10).
- 20 é a melhor em D = 20 e empata com 12 em D = 10 (p = 0,96); em D = 5, populações menores são um pouco melhores (0,238 com 8).

**Decisão:** 20 em todas as dimensões, e a exploração maior vai para a variante B (mais candidatos
sem gastar orçamento), como nos algoritmos assistidos por surrogate da literatura (o K-RVEA
reavalia 5 soluções por atualização; CHUGH et al., 2018). Alternativa opcional a discutir: população por
dimensão (ex.: 12 em D = 5).

### 6.2 Amostra inicial: 40 ✅

A amostra inicial são as soluções sorteadas e avaliadas antes da evolução. Na variante B, ela é o
primeiro conjunto de treino do Random Forest.

**No NSGA-II puro** (`1. baseline/experimento_amostra_inicial.py`, gráfico A1; 2.475 execuções por opção):

| D | 20 (clássico) | 40 | 11D − 1 (regra do K-RVEA) |
|---|---|---|---|
| 5 | 0.271 | **0.252** | 0.260 (54) |
| 10 | 0.292 | **0.280** | 0.298 (109) |
| 20 | 0.306 | **0.299** | 0.310 (219) |

40 é um pouco melhor nas três dimensões (p < 0,005; diferença de 0,01 a 0,02); 11D − 1 empata com 20
em D = 10 e 20.

**Na variante B** (`3. surrogate/experimento_amostra_inicial_b.py`, gráfico C2; instâncias 1 a 5,
100 candidatos):

| D | Variante A | B, amostra 20 | B, amostra 40 | B, amostra 11D − 1 |
|---|---|---|---|---|
| 5 | 0.252 | 0.187 | **0.175** | 0.188 |
| 10 | 0.274 | 0.229 | **0.220** | 0.256 |
| 20 | 0.284 | 0.267 | **0.258** | 0.272 |

40 empata com 20 em D = 5 e 10 (p = 0,43 e 0,50) e é melhor em D = 20 (p = 0,008); 11D − 1 é pior
nas três (p < 0,005).

**Decisão (09/11/2026): amostra inicial de 40 em todas as variantes.** ✅ O protocolo foi alterado
e o baseline refeito (seção 6.7). Os experimentos de decisão da Fase 3 foram feitos com 20 e ficam
como registro (a variante A com 20 está em `1. baseline/resultados/bbob_finais_ini20.csv`).

### 6.3 Candidatos por geração na variante B: 100 ✅

`3. surrogate/experimento_candidatos.py`, gráfico C1; instâncias 1 a 5 (275 execuções por dimensão):

| D | Variante A | B, 100 | B, 200 | B, 500 |
|---|---|---|---|---|
| 5 | 0.252 | **0.187** | **0.185** | **0.187** |
| 10 | 0.274 | **0.229** | **0.227** | **0.224** |
| 20 | 0.284 | **0.267** | **0.261** | 0.276 |

- As três são melhores que A em todas as dimensões (p < 10⁻⁵), vencendo em 62% a 72% das execuções.
- Entre si, empatam em D = 10 e 20; em D = 5, 200 e 500 foram um pouco piores (p = 0,05 e 0,001).

Com 20 avaliados por geração, 100, 200 e 500 candidatos significam que cada avaliação real vai
para o melhor de 5, de 10 e de 25 candidatos, respectivamente.

**Decisão:** 100, o mais barato, que empata ou ganha nas três dimensões.

### 6.4 Regra de pré-seleção: LCB com k = 1 ✅

`3. surrogate/experimento_preselecao.py`; D = 10, instâncias 1 e 2, 100 candidatos:

| Regra | Como escolhe os 20 | Mediana | Melhor que A em | Wilcoxon contra A |
|---|---|---|---|---|
| Variante A | — | 0.287 | — | — |
| `media` | pela previsão | 0.345 | 32% | **pior** (p = 2 × 10⁻⁷) |
| `mista` | metade pela previsão, metade sorteada | 0.301 | 44% | empate (p = 0,36) |
| `lcb`, k = 0,5 | previsão − 0,5 × incerteza | 0.256 | 65% | melhor (p = 0,001) |
| **`lcb`, k = 1** | **previsão − 1 × incerteza** | **0.238** | **66%** | **melhor (p = 0,001)** |
| `lcb`, k = 2 | previsão − 2 × incerteza | 0.271 | 51% | empate (p = 0,89) |
| `lcb`, k = 1, alvo em posto | igual, treinando com a ordem dos valores | 0.248 | 61% | melhor (p = 0,004) |
| oráculo (limite) | com a própria função | 0.131 | 99% | melhor (p = 10⁻¹⁹) |

- Escolher só pela previsão deixa B **pior** que A: o Random Forest não extrapola, e o algoritmo para de explorar.
- O LCB (*lower confidence bound*) dá chance às regiões onde o modelo sabe pouco: equilíbrio entre aproveitar e explorar (JONES; SCHONLAU; WELCH, 1998).
- O oráculo mostra que ainda há muito espaço para melhorar as previsões; é aí que o LLM pode ajudar.

### 6.5 Configuração do Random Forest ✅

Decidido em 09/11/2026.

- **100 árvores e retreino a cada geração:** valores padrão, **não ajustados**. O modelo já
  funciona (acerta bem a ordem dos candidatos: tau de Kendall médio 0,63; e a variante B vence a A),
  e ajustar esses detalhes custaria horas de experimento sem mudar a pergunta do trabalho. No
  artigo, isso é declarado como limitação e trabalho futuro.
- **Alvos min-max:** confirmado com `3. surrogate/experimento_alvos.py`, na configuração final
  (LCB, 100 candidatos, amostra 40), nas 55 funções × D = 5, 10, 20 × instâncias 1 a 5:

| D | min-max | posto | Wilcoxon pareado |
|---|---|---|---|
| 5 | 0.175 | **0.171** | posto melhor (p = 5 × 10⁻⁶) |
| 10 | **0.220** | 0.231 | empate (p = 0,35) |
| 20 | **0.258** | 0.268 | min-max melhor (p = 0,001) |

  Nenhuma das duas ganha em todas as dimensões. O min-max foi mantido: é melhor na dimensão mais
  difícil, empata em D = 10, é o mais simples de explicar e é o que os experimentos de decisão usaram.
- **Versão do scikit-learn:** o Random Forest muda entre versões; os números da variante B foram
  produzidos com a **1.8.0** (com a 1.9.1, a mesma execução de demonstração dá outro valor). A
  versão está fixada em `requirements.txt`. A variante A não depende dele.

### 6.6 Validação (testes de sanidade)

| Conjunto | Testes | Resultado |
|---|---|---|
| Benchmark (`testes_benchmark.py`) | B1 tamanho da suíte · B2 15 grupos · B3 instâncias diferentes · B4 orçamento e reprodutibilidade | 4/4 ✅ |
| Baseline (`testes_baseline.py`) | T1 convergência com 20.000 avaliações (delta_HV 0,0018; 0,0004; 0,0004 em f1, f2, f11, D = 5) · T2 orçamento exato · T3 reprodutibilidade · T4 amostra inicial · T5 COCO conta igual · T6 vence o acaso nas 55 funções (D = 10) | 6/6 ✅ |
| Variante B (`testes_surrogate.py`) | S1 com 20 candidatos B = A · S2 orçamento · S3 reprodutibilidade · S4 oráculo vence A em 100% (0,139 × 0,274) · S5 o modelo aprende (tau de Kendall médio 0,63) | 5/5 ✅ |
| Variante C (`testes_llm.py`) | L1 gancho vazio = B (e B = Fase 4) · L2 orçamento exato · L3 leitura da resposta (9 casos) · L4 cache reproduz a execução · L5 1 chamada por geração; resposta inválida vira B · L6 o RF escolhe propostas · L7 Claude Code simulado: sem `ANTHROPIC_API_KEY`, sem ferramentas, espera o limite de uso · L8 reprodução só com o cache (idêntica; erro se faltar resposta) | 8/8 ✅ |

### 6.7 Resultados do baseline (2.475 execuções, amostra inicial 40)

| D | Orçamento | NSGA-II (quartis) | Busca aleatória | NSGA-II melhor em | delta_HV ≤ 0,1 |
|---|---|---|---|---|---|
| 5 | 150 | **0.252** (0.128–0.400) | 0.384 | 84% | 19% |
| 10 | 300 | **0.280** (0.147–0.441) | 0.594 | 98% | 16% |
| 20 | 600 | **0.299** (0.178–0.472) | 0.727 | 100% | 12% |

O NSGA-II funciona, mas fica longe da referência (o corte de 0,1 é uma escolha nossa, não do COCO).
Os grupos mais difíceis são os multimodais e fracamente estruturados; os mais fáceis, os separáveis
e moderados (gráfico G1).

Com a amostra inicial antiga (20), as medianas eram 0,271 / 0,292 / 0,306, com o NSGA-II melhor que
o acaso em 78% / 97% / 100% das execuções. **Os slides do pitch usam esses números antigos**; se o
deck for reaproveitado (por exemplo, no pôster), atualizar os valores.

---

### 6.8 Resultado da comparação A × B (Fase 4) ✅

`4. comparacao_ab/README.md` e `resultados/ab_resumo.txt`. 2.475 execuções por variante, mesmas
seeds. Mediana do delta_HV final (menor é melhor):

| D | Orçamento | A: NSGA-II | B: NSGA-II + RF | Aleatória | B melhor que A | Wilcoxon pareado | B melhor em (funções) |
|---|---|---|---|---|---|---|---|
| 5 | 150 | 0.252 | **0.215** | 0.384 | 66% | p = 1 × 10⁻¹⁸ | 44 de 55 |
| 10 | 300 | 0.280 | **0.251** | 0.594 | 64% | p = 2 × 10⁻¹⁷ | 44 de 55 |
| 20 | 600 | 0.299 | **0.282** | 0.727 | 64% | p = 1 × 10⁻¹⁶ | 34 de 55 |

- **Economia de avaliações:** nas 64% a 66% das execuções em que B alcança a qualidade final de A,
  ela o faz com a mediana de **74%, 77% e 80% do orçamento** (D = 5, 10, 20): de 20% a 26% menos
  avaliações reais.
- **ECDF do COCO:** B fica um pouco acima de A nas três dimensões no fim do orçamento; as duas abaixo do "best 2016".
- **Onde ajuda e onde não:** B ajuda mais com objetivos moderados, separáveis e fracamente
  estruturados; não ajuda quando um objetivo multimodal se combina com outro difícil.
- **O Random Forest aprende:** tau de Kendall médio de 0,61 a 0,65, crescendo ao longo da execução
  (de ~0,55 na primeira geração para ~0,70 na última).
- **Custo:** B leva de 37× (D = 5) a 117× (D = 20) mais tempo por execução (até ~6 s), desprezível
  perto do custo de uma avaliação real no cenário simulado.
- **Sem efeito de ajuste:** nas instâncias 6 a 15 (não usadas nas decisões), B vence em 63% a 65%,
  como nas instâncias 1 a 5.

**Leitura para a hipótese:** o surrogate sozinho já entrega "qualidade melhor com o mesmo orçamento"
e "a mesma qualidade com menos avaliações" na maioria das execuções. A variante C precisa superar
**a B**, não só a A, para confirmar a hipótese completa.

### 6.9 Resultado da variante C (Fase 5) ✅

`5. llm/README.md` e `resultados/c_resumo.txt`. Subconjunto: 15 funções (uma por grupo) × D = 10 ×
15 instâncias = 225 execuções, pareadas com A e B (mesmas seeds). Controles rodados em 09/11/2026;
Claude rodado pela aluna em 10/11/2026. Mediana do delta_HV final (menor é melhor):

| Variante | Mediana do delta_HV | Vence B em | p (× B) | Avaliações gastas em propostas extras |
|---|---|---|---|---|
| A: NSGA-II | 0,243 | — | — | — |
| B: NSGA-II + RF | 0,214 | — | — | — |
| **C: NSGA-II + RF + Claude** | **0,206** | **57%** | **0,004** | 67% |
| C com falso "perturba" | 0,217 | 49% | 0,74 | 54% |
| C com falso "aleatório" | 0,216 | 44% | 0,12 | 9% |

Claude contra os controles (mesmas execuções): vence o "perturba" em 58% (p = 0,001) e o
"aleatório" em 64% (p = 4 × 10⁻⁶); contra A, vence em 77% (p = 3 × 10⁻¹⁵).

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
- **Limites (desta primeira rodada):** só D = 10 e 15 funções (uma por grupo); um modelo (Claude
  Haiku; o Claude Code registrou `claude-haiku-5-5` no piloto), um prompt e uma configuração, sem ajuste. (A economia de avaliações e a ECDF do COCO para C estão na seção 6.10.)

**Leitura para a hipótese:** no subconjunto, "o LLM propõe, o surrogate julga" entrega qualidade
melhor com o mesmo orçamento do que o NSGA-II puro **e** do que o NSGA-II + surrogate, e o ganho
sobre B vem do LLM (não de ter mais candidatos). A parte "mesma qualidade com menos avaliações"
está na seção 6.10; a ampliação para D = 5 e 20 está logo abaixo.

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

### 6.10 Comparação final A × B × C (Fase 6) ✅

`6. comparacao_final/README.md` e `resultados/final_resumo.txt`. Escopo da variante C: 15 funções
(uma por grupo) × D = 5, 10 e 20 × 15 instâncias = 225 execuções por variante e dimensão, pareadas.
Rodada pela aluna em 12/11/2026. Mediana do delta_HV final (menor é melhor):

| D | Aleatória | A | B | **C** | C vence B (p Holm) | C vence o controle "perturba" | C vence A | C atinge o final de A com | C melhor em |
|---|---|---|---|---|---|---|---|---|---|
| 5 | 0,375 | 0,237 | 0,191 | **0,188** | 58% (0,003) | **62% (p = 0,0002)** | 75% | 71% do orçamento | 9 de 15 |
| 10 | 0,525 | 0,243 | 0,214 | **0,206** | 57% (0,004) | **58% (p = 0,001)** | 77% | 76% do orçamento | 12 de 15 |
| 20 | 0,673 | 0,263 | 0,249 | **0,243** | 58% (0,035) | 52% (p = 0,85), empate | 66% | 77% do orçamento | 9 de 15 |

Nas 675 execuções juntas, C vence B em 57% (p = 3 × 10⁻⁶) e A em 73% (p = 2 × 10⁻³⁸).

- **Qualidade melhor com o mesmo orçamento:** sim, nas três dimensões, com significância depois da
  correção de Holm. A mediana cai 19%, 12% e 5% de A para B (D = 5, 10, 20) e mais 2%, 4% e 2% de B
  para C. O ganho do surrogate diminui com a dimensão; o do Claude é pequeno e estável.
- **Mesma qualidade com menos avaliações:** sim. C atinge o delta_HV final de A em 75%, 77% e 66% das
  execuções, gastando 71%, 76% e 77% do orçamento (**23% a 29% menos avaliações reais**); B gasta 75%,
  80% e 84%.
- **O ganho é do LLM em D = 5 e 10, não em D = 20.** Em D = 5 e 10, C vence também os dois controles
  (mesmos 120 candidatos, sem o Claude). Em D = 20, o controle "perturba" (cópias com ruído) também
  vence B e empata com C: com 20 variáveis, explorar perto das boas soluções basta, e o Claude não
  acrescenta nada. Hipótese a confirmar: com 20 variáveis e 20 exemplos no prompt, o Claude tem pouca
  informação, e as propostas viram perturbações locais (o RF gasta 84% das avaliações nelas).
- **Onde:** C tem a melhor mediana em 9, 12 e 9 das 15 funções. Ajuda de forma consistente em f05,
  f53, f26 e f37; não ajuda de forma consistente em f01 e f03; as demais variam com a dimensão (com 15
  instâncias por função, a leitura confiável é a agregada).
- **ECDF do COCO (D = 10, fim do orçamento):** C ≈ B ≈ 15% dos pares (função, alvo), A ≈ 13%,
  aleatória ≈ 7% (lido no gráfico); diferença pequena porque a maioria dos 58 alvos é inalcançável
  com 30 × D avaliações.
- **Custo:** 53 s, 176 s e 665 s por execução de C (D = 5, 10, 20), quase tudo esperando o Claude;
  10.575 chamadas ao todo, 0 falhas, ~25 h, sem custo em dinheiro. Desprezível no cenário em que cada
  avaliação real custa horas.

**Conclusão para a hipótese (no escopo testado):** confirmada nas três dimensões e nas duas formas:
com o mesmo orçamento, C termina melhor que A e que B; e C alcança a qualidade final de A gastando de
23% a 29% menos avaliações reais. O ganho sobre B é modesto (2% a 4% na mediana) e só pode ser
atribuído ao LLM em D = 5 e 10; em D = 20, um gerador simples de perturbações locais rende o mesmo.

## 7. Pontos para confirmar com a orientadora

**Decididos em 09/11/2026** (pela aluna, com base nos experimentos; comunicar à orientadora):
orçamento de 30 × D; amostra inicial de 40 em todas as variantes; Random Forest com 100 árvores,
retreino a cada geração e alvos min-max; pré-seleção LCB e 100 candidatos; o Claude chamado pelo
Claude Code com a assinatura, sem API paga. **Em 10/11/2026:** configuração da variante C mantida
(soma, Haiku com esforço baixo, 1 chamada por geração, prompt atual); Latin Hypercube não testado.

**Ainda em aberto:**

1. **Hipótese:** manter a versão com "menos avaliações ou qualidade melhor" ou usar só "menos avaliações".
2. **Escopo da variante C:** ampliado pela aluna em 10/11/2026 para D = 5 e 20 nas mesmas 15 funções e rodado (12/11/2026). Comunicar à orientadora o resultado: C melhor que A e B nas três dimensões; ganho atribuível ao LLM em D = 5 e 10, não em D = 20 (seção 6.10). As 55 funções (~39.000 chamadas) não couberam no prazo.
   A configuração da variante C (soma, Haiku com esforço baixo, 1 chamada por geração, prompt) foi **mantida** em 10/11/2026: escolhida antes dos resultados, sem ajuste (seção 3.6); comunicar à orientadora.
3. **População** (opcional): manter 20 em todas as dimensões (decisão atual) ou ajustar por dimensão (ex.: 12 em D = 5).
4. **Escopo do POC II**, agora que tudo passou para o POC I. ⚠️ Proposta no pôster: estado da arte
   (otimização bayesiana e evolutivos com surrogate), alocação adaptativa, contexto no prompt,
   dimensão alta e aplicações reais (seção 1).
5. **Título:** ⚠️ o pôster usou "Algoritmos evolutivos multiobjetivo assistidos por modelos substitutos
   e LLMs"; o título registrado é "Algoritmos evolutivos multiobjetivo mais eficientes por meio de modelo
   substituto e LLM". Confirmar qual vai no relatório final.

---

## 8. Riscos e plano B

| Risco | Plano B |
|---|---|
| Tempo das chamadas ou limite de uso da assinatura | Rodar a variante C no subconjunto (15 funções × D = 10); medir no piloto antes; o script espera o limite voltar e retoma pelo cache |
| Cobrança por uso sem querer | O código retira a `ANTHROPIC_API_KEY` do ambiente e confere que o login é o da assinatura; créditos de uso desligados na conta |
| Respostas do LLM inválidas ou irreprodutíveis | Validar e corrigir cada resposta; guardar em cache para reproduzir (feito: testes L3 a L5) |
| A variante C não melhorar a B | É um resultado válido; discutir em que funções e por quê |
| Experimentos longos (B leva ~1 h por configuração completa com 2 núcleos) | Dividir por função em processos paralelos e juntar as pastas do COCO (feito na Fase 4); decisões em subconjunto de instâncias |
| Atraso no cronograma | Fases 1 a 4 já formam um trabalho completo sobre o surrogate |
| Uso de IA no código e no texto | Declarar no relatório o papel da IA, como exigem as diretrizes da disciplina |

---

## 9. Entregas da disciplina

Pelas diretrizes do POC I/MSI I (DCC/UFMG, 2026):

| Entrega | Formato | Situação |
|---|---|---|
| Proposta | PDF no Moodle, até 10 páginas | ✅ entregue |
| Apresentação parcial | vídeo curto (pitch) | ✅ deck pronto (14 slides, ~5 min) |
| Apresentação final | pôster, avaliado por colegas, orientadores e convidados (27/11/2026) | ✅ pôster pronto |
| Relatório final | artigo científico no modelo IEEE (resumo, introdução, referencial, contribuição, conclusão, referências), PDF no Moodle até 01/12/2026 | ⏳ rascunho em LaTeX em `documentos/relatorio/` |

Cuidados das diretrizes: deixar claro o papel da IA no código e nos documentos; não transcrever
texto de terceiros sem citação; manter contato frequente com a orientadora.

---

## 10. Referências

Formato ABNT (NBR 6023); no relatório (modelo IEEE) as mesmas referências estão em estilo IEEE
(`documentos/relatorio/referencias.bib`). Conferidas na fonte em 22–27/11/2026: DEB et al. (2002),
HANSEN et al. (2021), TUŠAR et al. (2016), XIE et al. (2025), HU e ZHANG (2025) e LI et al. (2023).
As demais são referências clássicas cujos dados (volume, páginas) ainda devem ser conferidos.

ANTHROPIC. **Run Claude Code programmatically**. [S. l.], 2026. Disponível em:
https://code.claude.com/docs/en/headless. Acesso em: 9 nov. 2026.

ANTHROPIC. **Use Claude Code with your Pro or Max plan**. [S. l.], 2026. Disponível em:
https://support.claude.com/en/articles/11145838-use-claude-code-with-your-pro-or-max-plan.
Acesso em: 9 nov. 2026.

BREIMAN, L. Random forests. **Machine Learning**, v. 45, n. 1, p. 5-32, 2001.

BROCKHOFF, D.; TUŠAR, T.; TUŠAR, D.; WAGNER, T.; HANSEN, N.; AUGER, A. **Biobjective performance
assessment with the COCO platform**. arXiv:1605.01746, 2016.

CHUGH, T.; JIN, Y.; MIETTINEN, K.; HAKANEN, J.; SINDHYA, K. A surrogate-assisted reference vector
guided evolutionary algorithm for computationally expensive many-objective optimization.
**IEEE Transactions on Evolutionary Computation**, v. 22, n. 1, p. 129-142, 2018.

DEB, K.; PRATAP, A.; AGARWAL, S.; MEYARIVAN, T. A fast and elitist multiobjective genetic
algorithm: NSGA-II. **IEEE Transactions on Evolutionary Computation**, v. 6, n. 2, p. 182-197, 2002.

FORTIN, F.-A.; DE RAINVILLE, F.-M.; GARDNER, M.-A.; PARIZEAU, M.; GAGNÉ, C. DEAP: evolutionary
algorithms made easy. **Journal of Machine Learning Research**, v. 13, p. 2171-2175, 2012.

HANSEN, N.; AUGER, A.; ROS, R.; MERSMANN, O.; TUŠAR, T.; BROCKHOFF, D. COCO: a platform for
comparing continuous optimizers in a black-box setting. **Optimization Methods and Software**,
v. 36, n. 1, p. 114-144, 2021.

HOLM, S. A simple sequentially rejective multiple test procedure. **Scandinavian Journal of
Statistics**, v. 6, n. 2, p. 65-70, 1979.

HU, Q.; ZHANG, Q. Partition to evolve: niching-enhanced evolution with LLMs for automated
algorithm discovery. **Advances in Neural Information Processing Systems**, v. 38, 2025 (NeurIPS 2025;
alguns trabalhos citam o volume como 2026).

JONES, D. R.; SCHONLAU, M.; WELCH, W. J. Efficient global optimization of expensive black-box
functions. **Journal of Global Optimization**, v. 13, n. 4, p. 455-492, 1998.

KNOWLES, J. ParEGO: a hybrid algorithm with on-line landscape approximation for expensive
multiobjective optimization problems. **IEEE Transactions on Evolutionary Computation**, v. 10,
n. 1, p. 50-66, 2006.

LI, F.; YANG, Y.; SHANG, Z.; LI, S.; OUYANG, H. Kriging-assisted indicator-based evolutionary
algorithm for expensive multi-objective optimization. **Applied Soft Computing**, v. 147,
art. 110736, 2023.

PEDREGOSA, F. et al. Scikit-learn: machine learning in Python. **Journal of Machine Learning
Research**, v. 12, p. 2825-2830, 2011.

TUŠAR, T.; BROCKHOFF, D.; HANSEN, N.; AUGER, A. **COCO: the bi-objective black box optimization
benchmarking (bbob-biobj) test suite**. arXiv:1604.00359v1, 2016. (A versão mais recente do mesmo
número, de 2019, tem outro título e outra ordem de autores: BROCKHOFF et al., *Using well-understood
single-objective functions in multiobjective black-box optimization test suites*. Citar a v1.)

WILCOXON, F. Individual comparisons by ranking methods. **Biometrics Bulletin**, v. 1, n. 6,
p. 80-83, 1945.

XIE, L.; LI, G.; WANG, Z.; CHUNG, E.; GONG, M. **Large language model-driven surrogate-assisted
evolutionary algorithm for expensive optimization**. arXiv:2507.02892, 2025.
