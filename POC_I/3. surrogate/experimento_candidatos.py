"""
experimento_candidatos.py — Quantos candidatos a variante B deve gerar por geração?

Rode com:   python experimento_candidatos.py               (~1 h com 2 núcleos)
            python experimento_candidatos.py --so-analise

Compara 100, 200 e 500 candidatos (o Random Forest sempre escolhe 20) nas 55
funções x D = 5, 10, 20 x instâncias de ajuste (1 a 5), contra a variante A com
as mesmas seeds. Saída: resultados/candidatos.txt
"""

import sys
from multiprocessing import Pool

import executar
from protocolo import N_CANDIDATOS_OPCOES, INSTANCIAS_AJUSTE


def rodar(nc):
    executar.rodar_config(f"B_cand{nc}", INSTANCIAS_AJUSTE, n_candidatos=nc)
    return nc


if __name__ == "__main__":
    if "--so-analise" not in sys.argv:
        with Pool(2) as pool:
            for nc in pool.imap_unordered(rodar, N_CANDIDATOS_OPCOES):
                print(f"  {nc} candidatos: pronto", flush=True)
    res = {"A (NSGA-II)": executar.ler_variante_a(INSTANCIAS_AJUSTE)}
    for nc in N_CANDIDATOS_OPCOES:
        res[f"B {nc} cand."] = executar.ler_pasta(f"exdata/B_cand{nc}")
    linhas = [f"Variante B: número de candidatos por geração (instâncias {INSTANCIAS_AJUSTE[0]} "
              f"a {INSTANCIAS_AJUSTE[-1]}; {len(res['A (NSGA-II)'])} execuções por configuração)", ""]
    linhas += executar.tabela(res, "A (NSGA-II)")
    linhas += ["", "Comparação direta entre os números de candidatos (referência: 100)", ""]
    linhas += executar.tabela({k: v for k, v in res.items() if k.startswith("B")},
                              f"B {N_CANDIDATOS_OPCOES[0]} cand.")
    print("\n".join(linhas))
    with open("resultados/candidatos.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
