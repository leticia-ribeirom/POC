"""
nsga2_surrogate.py — Variante B do projeto: NSGA-II + Random Forest (surrogate).

É o NSGA-II da variante A (../1. baseline/nsga2_baseline.py) com UMA mudança,
entre "gerar filhos" e "avaliar":

  variante A:  gera 20 filhos  -> avalia os 20 de verdade
  variante B:  gera N candidatos (100, 200 ou 500, por cruzamento e mutação)
               -> o Random Forest PREVÊ os dois objetivos de cada um (de graça)
               -> a PRÉ-SELEÇÃO escolhe os 20 mais promissores pelas previsões
               -> só esses 20 são avaliados de verdade

Todo o resto (amostra inicial, torneio, SBX, mutação polinomial, sobrevivência
pelo selNSGA2, contador de orçamento, seed) é EXATAMENTE o da variante A. Por
isso, com N = 20 candidatos, B e A dão o mesmo resultado (teste S1).

Decisões desta versão (ver README, seção 2), marcadas como provisórias:
  - Random Forest: scikit-learn, 100 árvores, demais parâmetros padrão, um
    modelo para os dois objetivos (saída múltipla), objetivos normalizados
    para [0, 1] pelo mínimo e máximo do arquivo.          [PROVISÓRIO]
  - Treino: retreinado a cada geração com TODAS as avaliações reais feitas
    até ali (o arquivo do ContadorAvaliacoes).            [PROVISÓRIO]
  - Pré-seleção: frente de Pareto + crowding distance sobre os valores
    PREVISTOS (o mesmo critério do NSGA-II, aplicado às previsões). [PROVISÓRIO]
"""

import random
import time

import numpy as np
from deap import creator, tools
from scipy.stats import kendalltau
from sklearn.ensemble import RandomForestRegressor

import caminho_projeto  # noqa: F401  (acha as pastas do benchmark e do baseline)
from nsga2_baseline import ContadorAvaliacoes, montar_toolbox, objetivos, primeira_frente


# ---------------------------------------------------------------------------
# Surrogates: qualquer objeto com treinar(X, F) e prever(X) -> F_previsto
# ---------------------------------------------------------------------------
class SurrogateRF:
    """Random Forest de saída múltipla (prevê f1 e f2 ao mesmo tempo).

    alvo: como os objetivos são transformados antes do treino.
      "minmax": (f - mínimo) / (máximo - mínimo) do arquivo;
      "posto":  a POSIÇÃO de cada valor no arquivo (0 = o menor, 1 = o maior).
    No bbob-biobj os objetivos variam em várias ordens de grandeza; com
    "minmax", os valores enormes dominam o treino e o modelo perde resolução
    justamente na região boa. O posto não tem esse problema, e a dominância de
    Pareto não muda com ele (só a ordem dos valores importa).
    """

    def __init__(self, seed, n_arvores=100, alvo="minmax"):
        self.seed = seed
        self.n_arvores = n_arvores
        self.alvo = alvo

    def _transformar(self, F):
        if self.alvo == "minmax":
            return (F - self.min) / self.amp
        # posto: para cada objetivo, a fração de valores do arquivo menores que f
        return np.column_stack([np.searchsorted(self.ordenados[:, j], F[:, j]) / len(F)
                                for j in range(F.shape[1])])

    def treinar(self, X, F):
        self.min = F.min(axis=0)
        self.amp = np.where(F.max(axis=0) > self.min, F.max(axis=0) - self.min, 1.0)
        self.ordenados = np.sort(F, axis=0)
        self.modelo = RandomForestRegressor(n_estimators=self.n_arvores,
                                            random_state=self.seed, n_jobs=1)
        self.modelo.fit(X, self._transformar(F))

    def prever(self, X):
        """Previsão (na escala transformada: só a ORDEM importa para a pré-seleção)."""
        return self.modelo.predict(X)

    def prever_com_incerteza(self, X):
        """Média e desvio-padrão entre as árvores (a incerteza do modelo)."""
        por_arvore = np.stack([arv.predict(X) for arv in self.modelo.estimators_])
        return por_arvore.mean(axis=0), por_arvore.std(axis=0)


class SurrogateOraculo:
    """'Surrogate perfeito', só para teste: prevê com a própria função real,
    usando uma CÓPIA do problema que não é observada pelo COCO e não passa pelo
    contador. Mostra o melhor que a variante B poderia fazer com um modelo sem
    erro (teste S4)."""

    def __init__(self, funcao_copia):
        self.funcao = funcao_copia

    def treinar(self, X, F):
        pass

    def prever(self, X):
        return np.array([self.funcao(x) for x in X])

    def prever_com_incerteza(self, X):
        F = self.prever(X)
        return F, np.zeros_like(F)


# ---------------------------------------------------------------------------
# Variante B
# ---------------------------------------------------------------------------
def rodar_nsga2_surrogate(problema, tam_pop=20, n_candidatos=100, orcamento=300, seed=1,
                          n_inicial=None, surrogate=None, preselecao="lcb", k_lcb=1.0, prob_cx=0.9, eta_c=20.0,
                          eta_m=20.0, prob_mut_var=None, gerador_extra=None, verbose=False):
    """Executa uma rodada da variante B.

    n_candidatos: quantos filhos são gerados por geração antes do filtro
      (múltiplo de tam_pop). n_candidatos = tam_pop desliga o filtro.
    surrogate: None = SurrogateRF(seed); ou um objeto com treinar/prever.
    preselecao: como os n_avaliar são escolhidos entre os candidatos:
      "media": frente de Pareto + crowding sobre a previsão;
      "lcb":   o mesmo, sobre (previsão - k_lcb x incerteza), um critério
               otimista que favorece candidatos onde o modelo ainda sabe pouco;
      "mista": metade pela previsão, metade sorteada entre os outros candidatos.
    gerador_extra: None (padrão = variante B pura) ou uma função que recebe um
      dicionário de contexto (geração, arquivo de avaliações, população,
      limites) e devolve uma lista de vetores x. Esses vetores entram como
      candidatos EXTRAS, junto com os n_candidatos do cruzamento, e disputam a
      pré-seleção do surrogate em pé de igualdade. É o gancho da variante C
      (o operador LLM, pasta "5. llm").

    Retorna o mesmo dicionário do rodar_nsga2 da variante A, e cada geração do
    histórico também guarda a qualidade das previsões (tau de Kendall entre o
    previsto e o real dos filhos avaliados, por objetivo).
    """
    if tam_pop % 4 != 0:
        raise ValueError("tam_pop precisa ser múltiplo de 4 (exigência do selTournamentDCD).")
    if n_candidatos % tam_pop != 0 or n_candidatos < tam_pop:
        raise ValueError("n_candidatos precisa ser um múltiplo de tam_pop.")
    if n_inicial is None:
        n_inicial = tam_pop
    if n_inicial < tam_pop or orcamento < n_inicial:
        raise ValueError("Precisa de tam_pop <= n_inicial <= orcamento.")
    if prob_mut_var is None:
        prob_mut_var = 1.0 / problema["n_var"]
    if surrogate is None:
        surrogate = SurrogateRF(seed)

    random.seed(seed)
    np.random.seed(seed)
    avaliar = ContadorAvaliacoes(problema["funcao"], orcamento)
    tb = montar_toolbox(problema, avaliar, eta_c, eta_m, prob_mut_var)
    historico = []

    def registrar(geracao, pop, tau=None, n_extra=0, n_extra_escolhidos=0):
        historico.append(dict(geracao=geracao, avaliacoes=avaliar.n,
                              n_frente=len(primeira_frente(pop)),
                              frente=objetivos(primeira_frente(pop)), tau=tau,
                              n_extra=n_extra, n_extra_escolhidos=n_extra_escolhidos))
        if verbose:
            t = "  -  " if tau is None else f"{np.nanmean(tau):+.2f}"
            print(f"ger {geracao:4d} | aval {avaliar.n:5d} | tau do surrogate {t}")

    t0 = time.perf_counter()

    # Passo 1: amostra inicial avaliada de verdade (igual à variante A)
    amostra = tb.populacao(n=n_inicial)
    for ind in amostra:
        ind.fitness.values = tb.evaluate(ind)
    pop = tb.select(amostra, tam_pop)
    registrar(0, pop)

    geracao = 0
    while avaliar.restante > 0:
        geracao += 1
        n_avaliar = min(tam_pop, avaliar.restante)

        # Passos 2 e 3: gerar n_candidatos filhos, em blocos de tam_pop, cada
        # bloco exatamente como uma geração da variante A (torneio, SBX, mutação).
        candidatos = []
        for _ in range(n_candidatos // tam_pop):
            pais = tools.selTournamentDCD(pop, len(pop))
            filhos = [tb.clone(ind) for ind in pais]
            for f1, f2 in zip(filhos[::2], filhos[1::2]):
                if random.random() <= prob_cx:
                    tb.mate(f1, f2)
                tb.mutate(f1)
                tb.mutate(f2)
                del f1.fitness.values, f2.fitness.values
            candidatos.extend(filhos)

        # Passo 3a (variante C): candidatos extras propostos por outro gerador
        # (o LLM). Ficam dentro dos limites e são marcados para sabermos depois
        # quantos deles o surrogate escolheu.
        n_extra = 0
        if gerador_extra is not None:
            inf, sup = problema["limites"]
            contexto = dict(geracao=geracao, n_var=problema["n_var"], limites=(inf, sup),
                            arquivo_X=np.array(avaliar.arquivo_X), arquivo_F=np.array(avaliar.arquivo_F),
                            pop_X=np.array(pop, dtype=float), pop_F=objetivos(pop),
                            restante=avaliar.restante)
            for x in gerador_extra(contexto) or []:
                x = np.clip(np.asarray(x, dtype=float), inf, sup)
                ind = creator.Individuo(x.tolist())
                ind.extra = True
                candidatos.append(ind)
                n_extra += 1

        # Passo 3b (NOVO): o surrogate escolhe quem será avaliado.
        tau = None
        if n_candidatos == tam_pop and n_extra == 0:
            escolhidos = candidatos[:n_avaliar]          # sem filtro: igual à variante A
            previsto = None
        else:
            surrogate.treinar(np.array(avaliar.arquivo_X), np.array(avaliar.arquivo_F))
            X_cand = np.array(candidatos, dtype=float)
            if preselecao == "lcb":
                media, incerteza = surrogate.prever_com_incerteza(X_cand)
                criterio = media - k_lcb * incerteza
            else:
                media = surrogate.prever(X_cand)
                criterio = media
            for ind, c in zip(candidatos, criterio):
                ind.fitness.values = tuple(c)
            if preselecao == "mista":
                n_mod = n_avaliar // 2
                escolhidos = tools.selNSGA2(candidatos, n_mod)
                resto = [c for c in candidatos if all(c is not e for e in escolhidos)]
                escolhidos = escolhidos + random.sample(resto, n_avaliar - n_mod)
            else:
                escolhidos = tools.selNSGA2(candidatos, n_avaliar)
            # guarda a previsão (média) dos escolhidos para medir o erro depois
            idx = {id(c): i for i, c in enumerate(candidatos)}
            previsto = media[[idx[id(e)] for e in escolhidos]]
            for ind in escolhidos:
                del ind.fitness.values

        n_extra_escolhidos = sum(1 for e in escolhidos if getattr(e, "extra", False))

        # Passo 4: avaliação REAL só dos escolhidos
        for ind in escolhidos:
            ind.fitness.values = tb.evaluate(ind)

        # Qualidade da previsão nos escolhidos (fora da amostra de treino):
        # tau de Kendall = concordância de ordem entre previsto e real (1 = perfeita).
        if previsto is not None and len(escolhidos) > 2:
            real = objetivos(escolhidos)
            tau = [kendalltau(previsto[:, j], real[:, j])[0] for j in range(2)]

        # Passo 5: sobrevivência elitista (igual à variante A)
        pop = tb.select(pop + escolhidos, tam_pop)
        registrar(geracao, pop, tau, n_extra, n_extra_escolhidos)

    return dict(
        pop_final=pop,
        frente_final=objetivos(primeira_frente(pop)),
        historico=historico,
        arquivo_X=np.array(avaliar.arquivo_X),
        arquivo_F=np.array(avaliar.arquivo_F),
        avaliacoes=avaliar.n,
        tempo_s=time.perf_counter() - t0,
        config=dict(problema=problema["nome"], n_var=problema["n_var"], tam_pop=tam_pop,
                    n_candidatos=n_candidatos, n_inicial=n_inicial, orcamento=orcamento,
                    seed=seed, surrogate=type(surrogate).__name__, preselecao=preselecao,
                    gerador_extra=None if gerador_extra is None else getattr(
                        gerador_extra, "nome", type(gerador_extra).__name__)),
    )


if __name__ == "__main__":
    # Demonstração: f1, D = 10, instância 1, 100 candidatos, com o COCO medindo.
    from coco_utils import rodar_no_bbob, ler_resultados_finais
    from protocolo import PROTOCOLO_BBOB as P, orcamento, seed_da_instancia

    ultimo = {}

    def otimizador(problema, orc, seed):
        ultimo["r"] = rodar_nsga2_surrogate(problema, tam_pop=P["tam_pop"], n_candidatos=100,
                                            n_inicial=P["n_inicial"], orcamento=orc,
                                            seed=seed, verbose=True)

    pasta = rodar_no_bbob(otimizador, "demo_B", funcoes=[1], dimensoes=[10], instancias=[1],
                          orcamento=orcamento, seed=seed_da_instancia, progresso=False)
    r = ultimo["r"]
    print(f"\nProblema: {r['config']['problema']} | avaliações: {r['avaliacoes']} | "
          f"delta_HV final (COCO): {ler_resultados_finais(pasta)[0]['delta_hv']:.3f} "
          f"(variante A: 0.215) | tempo: {r['tempo_s']:.1f}s")
