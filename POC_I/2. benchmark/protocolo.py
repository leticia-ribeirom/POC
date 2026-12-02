"""
protocolo.py — Protocolo experimental do projeto (decidido em 13/10/2026,
na reunião com a orientadora).

Todas as variantes (A: NSGA-II, B: NSGA-II + surrogate, C: NSGA-II +
surrogate + LLM) usam exatamente estes valores, para a comparação ser justa.
Ver README desta pasta (benchmark) e de ../1. baseline (algoritmo).
"""

# ---------------------------------------------------------------------------
# Benchmark e cenário experimental
# ---------------------------------------------------------------------------
PROTOCOLO_BBOB = dict(
    suite="bbob-biobj",              # 55 funções de 2 objetivos (COCO)
    funcoes=list(range(1, 56)),      # todas as 55
    dimensoes=[5, 10, 20],           # número de variáveis de decisão
    instancias=list(range(1, 16)),   # 15 instâncias = 15 repetições
    orcamento_por_dimensao=30,       # orçamento = 30 x D avaliações reais
                                     # (D=5: 150, D=10: 300, D=20: 600)
                                     # ✅ decidido em 09/11/2026
    # Configuração comum às três variantes (decidida no bbob-biobj,
    # ../1. baseline/experimento_populacao.py e experimento_amostra_inicial.py)
    tam_pop=20,                      # soluções mantidas por geração
    n_inicial=40,                    # amostra inicial: 40 desde 09/11/2026 (era 20; ver PLANO_POC_I.md, 6.2)
)


def orcamento(dimensao):
    """Número de avaliações reais permitidas para uma dimensão."""
    return PROTOCOLO_BBOB["orcamento_por_dimensao"] * dimensao


def seed_da_instancia(instancia):
    """Uma execução por instância. A seed do algoritmo é o próprio número da
    instância, igual para todas as variantes e funções. Assim, a variante A e
    a variante B partem da mesma amostra inicial em cada instância."""
    return instancia


# ---------------------------------------------------------------------------
# Variante B (surrogate): candidatos gerados por geração, ANTES do filtro do
# Random Forest. Só tam_pop (20) são avaliados de verdade, então o orçamento por
# geração não muda. Decidido em 13/10/2026: ampliar a exploração por aqui (e
# não pela população). Os três valores serão comparados na Fase 3.
# ---------------------------------------------------------------------------
N_CANDIDATOS_OPCOES = [100, 200, 500]
# Resultado da Fase 3 (experimento_candidatos.py): os três empatam em D = 10 e
# D = 20; em D = 5, 500 foi um pouco pior. Escolhido 100, o mais barato. ✅
N_CANDIDATOS_FASE3 = 100

# Configuração do Random Forest e da pré-seleção (Fase 3; ver "3. surrogate/README.md").
SURROGATE = dict(
    n_arvores=100,          # árvores: padrão do scikit-learn, não ajustado     ✅ (09/11/2026)
    alvo="minmax",          # objetivos normalizados pelo arquivo (x posto)     ✅ (09/11/2026)
    retreino="toda geração",  # com todas as avaliações reais até ali          ✅ (09/11/2026)
    preselecao="lcb",       # previsão - k x incerteza, depois Pareto + crowding ✅
    k_lcb=1.0,              # peso da incerteza (testados 0.5, 1 e 2)           ✅
)
# Os experimentos de DECISÃO da Fase 3 usam só as instâncias 1 a 5 (um terço),
# por causa do tempo; a comparação final A x B (Fase 4) usa as 15.
INSTANCIAS_AJUSTE = list(range(1, 6))

# Amostra inicial: decidido em 09/11/2026 usar 40 em TODAS as variantes (era 20).
# Evidência: na variante A, 40 foi um pouco melhor que 20 nas três dimensões
# (1. baseline/experimento_amostra_inicial.py); na variante B, empatou em D = 5
# e 10 e foi melhor em D = 20, e 11D - 1 foi pior (experimento_amostra_inicial_b.py).
# Os experimentos de decisão da Fase 3 foram feitos com 20 e ficam como registro.

# ---------------------------------------------------------------------------
# Variante C (LLM). Decidido em 13/10/2026: o Claude (Anthropic). Decidido em
# 09/11/2026: o Claude é chamado pelo Claude Code com a ASSINATURA da aluna
# (Pro/Max), sem chave de API e sem cobrança por uso; as chamadas contam no
# limite de uso da assinatura. Os demais valores foram escolhidos antes dos
# resultados (os mais simples e leves) e MANTIDOS em 10/11/2026, sem ajuste
# (ver PLANO_POC_I.md, seção 3.6). Só o escopo continua em aberto.
# ---------------------------------------------------------------------------
LLM_PROVEDOR = "Anthropic (Claude, pelo Claude Code com a assinatura)"
LLM = dict(
    modelo="haiku",              # apelido do Claude Code para o Haiku atual (o mais leve)
    esforco="low",               # --effort: pouco raciocínio antes de responder
    chamadas_por_geracao=1,
    n_propostas=20,              # vetores pedidos por chamada
    n_exemplos=20,               # soluções mostradas no prompt (a população atual)
    modo="soma",                 # as propostas SOMAM-SE aos 100 candidatos (não substituem)
    processos=2,                 # execuções em paralelo no experimento com o Claude
)
# Escopo da variante C: uma função por grupo (a primeira de cada um dos 15 grupos),
# 15 instâncias. D = 10 rodado em 10/11/2026; AMPLIADO em 10/11/2026 para D = 5 e 20
# (decisão da aluna, a comunicar à orientadora), para ver se o efeito do LLM depende
# da dimensão (na Fase 4, o ganho do surrogate diminuiu em D = 20).
FUNCOES_SUBCONJUNTO = [1, 3, 5, 7, 9, 20, 22, 24, 26, 35, 37, 39, 46, 48, 53]
DIMENSOES_SUBCONJUNTO = [5, 10, 20]
