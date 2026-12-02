"""
experimento_ab.py — Fase 4: comparação completa da variante A com a variante B.

Rode com:   python experimento_ab.py        (~1 h 30 min com 2 núcleos)
Depois:     python analise_ab.py            (tabelas, gráficos e ECDF)

Protocolo completo (2. benchmark/protocolo.py): 55 funções x D = 5, 10, 20 x
instâncias 1 a 15 = 2.475 execuções por algoritmo, orçamento 30 x D, amostra
inicial 40, seed = número da instância (a mesma para A e B).

  A_NSGA2      variante A: NSGA-II puro
  B_NSGA+RF   variante B: NSGA-II + Random Forest (LCB, 100 candidatos)
  Aleatoria    busca aleatória (o piso)

A variante B é a mais lenta. Ela roda em duas partes, uma em cada núcleo,
divididas POR FUNÇÃO (D = 20 das funções 1 a 40; o resto), e as duas pastas do
COCO são juntadas no fim numa só (exdata/B_NSGA+RF), para o cocopp tratá-la
como um único algoritmo. Como cada parte tem funções diferentes, nenhum arquivo
de dados se repete; só os .info (um por grupo de funções) são renomeados.

Saídas:
  exdata/A_NSGA2, exdata/B_NSGA+RF, exdata/Aleatoria   dados do COCO
  resultados/execucoes_ab.csv     tempo de cada execução de A e B
  resultados/surrogate_tau.csv    qualidade da previsão (tau de Kendall) por geração
"""

import csv
import os
import shutil
import time
from multiprocessing import Pool

import caminho_projeto  # noqa: F401
from busca_aleatoria import busca_aleatoria
from coco_utils import rodar_no_bbob
from nsga2_baseline import rodar_nsga2
from nsga2_surrogate import rodar_nsga2_surrogate, SurrogateRF
from protocolo import (PROTOCOLO_BBOB as P, SURROGATE, N_CANDIDATOS_FASE3, orcamento,
                       seed_da_instancia)

NOME_A, NOME_B, NOME_R = "A_NSGA2", "B_NSGA+RF", "Aleatoria"
# As duas partes da variante B: (nome da pasta, funções, dimensões)
PARTES_B = [
    [("B_parte1", list(range(1, 41)), [20])],
    [("B_parte2", list(range(41, 56)), [20]), ("B_parte3", P["funcoes"], [5, 10])],
]


def _chave(problema):
    c = problema["coco"]
    return c.id_function, c.dimension, c.id_instance


def rodar_a():
    """Variante A, com o tempo de cada execução."""
    linhas = []

    def otimizador(problema, orc, seed):
        r = rodar_nsga2(problema, tam_pop=P["tam_pop"], n_inicial=P["n_inicial"],
                        orcamento=orc, seed=seed)
        linhas.append((NOME_A,) + _chave(problema) + (r["tempo_s"],))
    rodar_no_bbob(otimizador, NOME_A, P["funcoes"], P["dimensoes"], P["instancias"],
                  orcamento, seed_da_instancia, progresso=False)
    return linhas


def rodar_parte_b(partes):
    """Uma parte da variante B: tempos e tau de Kendall de cada geração."""
    tempos, taus = [], []

    def otimizador(problema, orc, seed):
        r = rodar_nsga2_surrogate(
            problema, tam_pop=P["tam_pop"], n_candidatos=N_CANDIDATOS_FASE3,
            n_inicial=P["n_inicial"], orcamento=orc, seed=seed,
            surrogate=SurrogateRF(seed, n_arvores=SURROGATE["n_arvores"], alvo=SURROGATE["alvo"]),
            preselecao=SURROGATE["preselecao"], k_lcb=SURROGATE["k_lcb"])
        k = _chave(problema)
        tempos.append((NOME_B,) + k + (r["tempo_s"],))
        for h in r["historico"]:
            if h["tau"] is not None:
                taus.append(k + (h["geracao"], h["avaliacoes"], h["tau"][0], h["tau"][1]))
    for nome, funcoes, dims in partes:
        rodar_no_bbob(otimizador, nome, funcoes, dims, P["instancias"], orcamento,
                      seed_da_instancia, progresso=False)
        print(f"  {nome}: pronta", flush=True)
    return tempos, taus


def juntar_partes_b():
    """Junta exdata/B_parte* em exdata/B_NSGA+RF (renomeando os .info)."""
    destino = os.path.join("exdata", NOME_B)
    if os.path.exists(destino):
        shutil.rmtree(destino)
    os.makedirs(destino)
    for parte in [n for grupo in PARTES_B for n, _, _ in grupo]:
        origem = os.path.join("exdata", parte)
        for raiz, _, arquivos in os.walk(origem):
            rel = os.path.relpath(raiz, origem)
            os.makedirs(os.path.join(destino, rel), exist_ok=True)
            for a in arquivos:
                novo = a.replace(".info", f"_{parte}.info") if a.endswith(".info") else a
                alvo = os.path.join(destino, rel, novo)
                if os.path.exists(alvo):
                    raise RuntimeError(f"Arquivo repetido ao juntar as partes: {alvo}")
                texto = open(os.path.join(raiz, a), encoding="utf-8").read()
                if a.endswith(".info"):
                    texto = texto.replace(f"algorithm = '{parte}'", f"algorithm = '{NOME_B}'")
                open(alvo, "w", encoding="utf-8").write(texto)
        shutil.rmtree(origem)


if __name__ == "__main__":
    os.makedirs("resultados", exist_ok=True)
    t0 = time.perf_counter()
    print(f"Protocolo: {len(P['funcoes'])} funções x D = {P['dimensoes']} x "
          f"{len(P['instancias'])} instâncias; orçamento {P['orcamento_por_dimensao']} x D; "
          f"população {P['tam_pop']}; amostra inicial {P['n_inicial']}; "
          f"B com {N_CANDIDATOS_FASE3} candidatos e pré-seleção {SURROGATE['preselecao']}", flush=True)
    with Pool(2) as pool:
        trabalho_b = pool.map_async(rodar_parte_b, PARTES_B)
        print("Variante A e busca aleatória...", flush=True)
        tempos = rodar_a()
        rodar_no_bbob(busca_aleatoria, NOME_R, P["funcoes"], P["dimensoes"], P["instancias"],
                      orcamento, seed_da_instancia, progresso=False)
        print("  A e busca aleatória: prontas. Esperando a variante B...", flush=True)
        taus = []
        for tb, ta in trabalho_b.get():
            tempos += tb
            taus += ta
    juntar_partes_b()
    with open("resultados/execucoes_ab.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["algoritmo", "funcao", "dimensao", "instancia", "tempo_s"])
        w.writerows(sorted(tempos))
    with open("resultados/surrogate_tau.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["funcao", "dimensao", "instancia", "geracao", "avaliacoes", "tau_f1", "tau_f2"])
        w.writerows(sorted(taus))
    print(f"Pronto em {(time.perf_counter() - t0) / 60:.0f} min. Agora rode: python analise_ab.py")
