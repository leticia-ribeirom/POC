"""
experimento_amostra_inicial_b.py — Uma amostra inicial maior ajuda o Random Forest?

Rode com:   python experimento_amostra_inicial_b.py          (~40 min com 2 núcleos)
            python experimento_amostra_inicial_b.py --so-analise

Na variante B, a amostra inicial é o primeiro conjunto de treino do Random
Forest. Este experimento compara 20, 40 e 11D - 1 soluções iniciais, com o
número de candidatos escolhido em experimento_candidatos.py, nas instâncias de
ajuste (1 a 5). A configuração com 20 reaproveita os dados daquele experimento.
Saída: resultados/amostra_inicial_b.txt
"""

import os
import sys
from multiprocessing import Pool

import executar
from protocolo import N_CANDIDATOS_FASE3 as NC, INSTANCIAS_AJUSTE

OPCOES = {"40": lambda d: 40, "11D-1": lambda d: 11 * d - 1}


def rodar(nome):
    executar.rodar_config(f"B_ini{nome}", INSTANCIAS_AJUSTE, n_candidatos=NC, n_inicial=OPCOES[nome])
    return nome


if __name__ == "__main__":
    if not os.path.isdir(f"exdata/B_cand{NC}"):
        sys.exit(f"Rode antes experimento_candidatos.py (falta exdata/B_cand{NC}).")
    if "--so-analise" not in sys.argv:
        with Pool(2) as pool:
            for n in pool.imap_unordered(rodar, list(OPCOES)):
                print(f"  amostra {n}: pronto", flush=True)
    res = {"A (NSGA-II)": executar.ler_variante_a(INSTANCIAS_AJUSTE),
           "B ini 20": executar.ler_pasta(f"exdata/B_cand{NC}")}
    for n in OPCOES:
        res[f"B ini {n}"] = executar.ler_pasta(f"exdata/B_ini{n}")
    linhas = [f"Variante B ({NC} candidatos): amostra inicial 20, 40 e 11D-1 "
              f"(instâncias {INSTANCIAS_AJUSTE[0]} a {INSTANCIAS_AJUSTE[-1]})", ""]
    linhas += executar.tabela(res, "B ini 20")
    print("\n".join(linhas))
    with open("resultados/amostra_inicial_b.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
