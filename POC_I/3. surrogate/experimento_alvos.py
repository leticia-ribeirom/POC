"""
experimento_alvos.py — Confirma a escolha dos alvos do Random Forest.

Rode com:   python experimento_alvos.py              (~50 min com 2 núcleos)
            python experimento_alvos.py --so-analise

Compara as duas formas de transformar os objetivos antes do treino, na
configuração final da variante B (LCB k = 1, 100 candidatos, amostra inicial
40), nas 55 funções x D = 5, 10, 20 x instâncias de ajuste (1 a 5):

  minmax  (f - mínimo) / (máximo - mínimo) das avaliações já feitas
  posto   a posição de cada valor na ordem das avaliações já feitas

Saída: resultados/alvos.txt
"""

import sys
from multiprocessing import Pool

import executar
from protocolo import INSTANCIAS_AJUSTE, PROTOCOLO_BBOB as P

ALVOS = ["minmax", "posto"]


def rodar(alvo):
    executar.rodar_config(f"B_alvo_{alvo}", INSTANCIAS_AJUSTE, n_candidatos=100,
                          n_inicial=P["n_inicial"], alvo=alvo)
    return alvo


if __name__ == "__main__":
    if "--so-analise" not in sys.argv:
        with Pool(2) as pool:
            for a in pool.imap_unordered(rodar, ALVOS):
                print(f"  alvo {a}: pronto", flush=True)
    res = {f"B {a}": executar.ler_pasta(f"exdata/B_alvo_{a}") for a in ALVOS}
    linhas = [f"Alvos do Random Forest (LCB k = 1, 100 candidatos, amostra inicial {P['n_inicial']}; "
              f"instâncias {INSTANCIAS_AJUSTE[0]} a {INSTANCIAS_AJUSTE[-1]})", ""]
    linhas += executar.tabela(res, "B minmax")
    print("\n".join(linhas))
    with open("resultados/alvos.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
