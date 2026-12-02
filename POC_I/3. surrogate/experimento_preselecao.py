"""
experimento_preselecao.py — Como o Random Forest deve escolher os 20 candidatos?

Rode com:   python experimento_preselecao.py               (~25 min com 2 núcleos)
            python experimento_preselecao.py --so-analise

Sondagem rápida em D = 10, 55 funções, instâncias 1 e 2 (110 execuções por
regra), 100 candidatos, contra a variante A com as mesmas seeds:

  media        frente de Pareto + crowding sobre a PREVISÃO do Random Forest
  mista        metade pela previsão, metade sorteada entre os outros candidatos
  lcb k=0.5/1/2  previsão - k x incerteza (desvio entre as árvores): otimista,
               favorece candidatos onde o modelo ainda sabe pouco
  lcb k=1 posto  o mesmo, com os objetivos transformados em posto (ordem) no treino
  oraculo      "surrogate perfeito" (prevê com a própria função): o limite

Saída: resultados/preselecao.txt
"""

import sys
from multiprocessing import Pool

import cocoex

import executar
from coco_utils import rodar_no_bbob
from nsga2_surrogate import rodar_nsga2_surrogate, SurrogateOraculo
from problemas import obter_problema_bbob
from protocolo import orcamento, seed_da_instancia

INSTANCIAS = [1, 2]
REGRAS = {"media": dict(preselecao="media"), "mista": dict(preselecao="mista"),
          "lcb k=0.5": dict(preselecao="lcb", k_lcb=0.5), "lcb k=1": dict(preselecao="lcb", k_lcb=1.0),
          "lcb k=2": dict(preselecao="lcb", k_lcb=2.0),
          "lcb k=1 posto": dict(preselecao="lcb", k_lcb=1.0, alvo="posto")}


def pasta(nome):
    return "pre_" + nome.replace(" ", "").replace("=", "").replace(".", "")


def rodar(nome):
    if nome == "oraculo":
        copias = cocoex.Suite("bbob-biobj", "", "")

        def oraculo(pr, orc, seed):
            c = pr["coco"]
            copia = obter_problema_bbob(copias.get_problem_by_function_dimension_instance(
                c.id_function, c.dimension, c.id_instance))
            rodar_nsga2_surrogate(pr, n_candidatos=100, orcamento=orc, seed=seed,
                                  surrogate=SurrogateOraculo(copia["funcao"]))
        rodar_no_bbob(oraculo, pasta(nome), list(range(1, 56)), [10], INSTANCIAS,
                      orcamento, seed_da_instancia, progresso=False)
    else:
        executar.rodar_config(pasta(nome), INSTANCIAS, n_candidatos=100, dimensoes=[10], **REGRAS[nome])
    return nome


if __name__ == "__main__":
    nomes = list(REGRAS) + ["oraculo"]
    if "--so-analise" not in sys.argv:
        with Pool(2) as pool:
            for n in pool.imap_unordered(rodar, nomes):
                print(f"  {n}: pronto", flush=True)
    res = {"A (NSGA-II)": executar.ler_variante_a(INSTANCIAS)}
    res["A (NSGA-II)"] = {k: v for k, v in res["A (NSGA-II)"].items() if k[1] == 10}
    for n in nomes:
        res[n] = executar.ler_pasta(f"exdata/{pasta(n)}")
    linhas = ["Pré-seleção da variante B: D = 10, 55 funções, instâncias 1 e 2, 100 candidatos", ""]
    linhas += executar.tabela(res, "A (NSGA-II)", dimensoes=[10])
    print("\n".join(linhas))
    with open("resultados/preselecao.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
