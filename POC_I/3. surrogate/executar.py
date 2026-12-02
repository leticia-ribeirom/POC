"""
executar.py — Funções comuns aos experimentos da Fase 3: rodar uma configuração
da variante B no bbob-biobj e comparar resultados com a variante A.
"""

import csv
import os

import numpy as np
from scipy.stats import wilcoxon

import caminho_projeto
from coco_utils import rodar_no_bbob, ler_resultados_finais
from nsga2_surrogate import rodar_nsga2_surrogate, SurrogateRF
from protocolo import PROTOCOLO_BBOB as P, SURROGATE, orcamento, seed_da_instancia

# Os experimentos de decisão da Fase 3 foram feitos com amostra inicial 20, então a
# variante A de comparação é a do baseline com 20 (guardado em bbob_finais_ini20.csv).
CSV_A = os.path.join(caminho_projeto.PASTA_BASELINE, "resultados", "bbob_finais_ini20.csv")


def rodar_config(nome, instancias, n_candidatos=100, n_inicial=None, dimensoes=None,
                 funcoes=None, **extra):
    """Roda a variante B nas funções x dimensões x instâncias e devolve
    {(funcao, dimensao, instancia): delta_hv final}."""
    def otimizador(problema, orc, seed):
        ni = n_inicial(problema["n_var"]) if callable(n_inicial) else n_inicial
        rodar_nsga2_surrogate(
            problema, tam_pop=P["tam_pop"], n_candidatos=n_candidatos, n_inicial=ni,
            orcamento=orc, seed=seed,
            surrogate=SurrogateRF(seed, n_arvores=SURROGATE["n_arvores"],
                                  alvo=extra.get("alvo", SURROGATE["alvo"])),
            preselecao=extra.get("preselecao", SURROGATE["preselecao"]),
            k_lcb=extra.get("k_lcb", SURROGATE["k_lcb"]))
    pasta = rodar_no_bbob(otimizador, nome, funcoes or P["funcoes"], dimensoes or P["dimensoes"],
                          instancias, orcamento, seed_da_instancia, progresso=False)
    return ler_pasta(pasta)


def ler_pasta(pasta):
    return {(r["funcao"], r["dimensao"], r["instancia"]): r["delta_hv"]
            for r in ler_resultados_finais(pasta)}


def ler_variante_a(instancias):
    """delta_HV final da variante A com amostra inicial 20 (mesmas seeds da Fase 3)."""
    res = {}
    with open(CSV_A, encoding="utf-8") as f:
        for l in csv.DictReader(f):
            if l["algoritmo"] == "NSGA-II" and int(l["instancia"]) in instancias:
                res[(int(l["funcao"]), int(l["dimensao"]), int(l["instancia"]))] = float(l["delta_hv"])
    return res


def tabela(resultados, referencia, dimensoes=None):
    """Linhas de texto: mediana por dimensão de cada configuração, % de execuções
    melhores que a referência e Wilcoxon pareado contra a referência."""
    dimensoes = dimensoes or P["dimensoes"]
    nomes = list(resultados)
    linhas = ["Mediana de delta_HV final (menor é melhor)",
              " D | " + " | ".join(f"{n:>14}" for n in nomes)]
    for d in dimensoes:
        ks = [k for k in resultados[referencia] if k[1] == d]
        linhas.append(f"{d:>2} | " + " | ".join(
            f"{np.median([resultados[n][k] for k in ks]):14.3f}" for n in nomes))
    linhas += ["", f"Contra '{referencia}': % de execuções melhores | Wilcoxon pareado (p) | quem é melhor"]
    for d in dimensoes:
        ks = [k for k in resultados[referencia] if k[1] == d]
        b = np.array([resultados[referencia][k] for k in ks])
        partes = []
        for n in nomes:
            if n == referencia:
                continue
            a = np.array([resultados[n][k] for k in ks])
            p = wilcoxon(a, b).pvalue
            melhor = n if np.median(a - b) < 0 else referencia
            partes.append(f"{n}: {100 * np.mean(a < b):3.0f}% | p = {p:.1e} | {melhor}")
        linhas.append(f"{d:>2} | " + "  ||  ".join(partes))
    return linhas
