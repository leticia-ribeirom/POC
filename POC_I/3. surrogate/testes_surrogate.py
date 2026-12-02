"""
testes_surrogate.py — Testes de sanidade da variante B (NSGA-II + Random Forest).

Rode com:   python testes_surrogate.py      (~3 min)
Saída:      resultados/relatorio_testes_surrogate.txt

  S1  Sem filtro, B = A: com 20 candidatos (nada para filtrar), a variante B
      faz exatamente as mesmas avaliações que a variante A.
  S2  Orçamento: usa exatamente 30 x D avaliações, e o COCO conta o mesmo.
      As previsões do Random Forest não gastam orçamento.
  S3  Reprodutibilidade: mesma seed -> mesmo resultado.
  S4  Surrogate perfeito: trocando o Random Forest por um "oráculo" que prevê
      com a própria função, B fica muito melhor que A. Mostra que o mecanismo
      de filtro funciona e qual é o limite do que um modelo poderia dar.
  S5  O Random Forest aprende: a ordem prevista para os escolhidos concorda com
      a ordem real (tau de Kendall médio claramente acima de 0, que seria o acaso).
"""

import os
import shutil

import cocoex
import numpy as np

import caminho_projeto  # noqa: F401
from coco_utils import rodar_no_bbob, ler_resultados_finais
from nsga2_baseline import rodar_nsga2
from nsga2_surrogate import rodar_nsga2_surrogate, SurrogateOraculo
from problemas import obter_problema_bbob
from protocolo import PROTOCOLO_BBOB as P, orcamento

os.makedirs("resultados", exist_ok=True)
linhas, ok = [], {}
_suites = []


def log(msg=""):
    print(msg)
    linhas.append(msg)


def resultado(nome, passou, detalhe):
    ok[nome] = passou
    log(f"[{'PASSOU' if passou else 'FALHOU'}] {nome}: {detalhe}")


def problema(funcao, dim, inst=1):
    """Um problema do bbob-biobj sem observador do COCO."""
    suite = cocoex.Suite("bbob-biobj", "", "")
    _suites.append(suite)
    return obter_problema_bbob(suite.get_problem_by_function_dimension_instance(funcao, dim, inst))


# ---------------------------------------------------------------------------
log("S1 — Com 20 candidatos (sem filtro), a variante B é igual à variante A")
iguais = []
for f in (1, 20, 46):
    pr = problema(f, 10)
    a = rodar_nsga2(pr, tam_pop=20, orcamento=300, seed=1)
    b = rodar_nsga2_surrogate(pr, tam_pop=20, n_candidatos=20, orcamento=300, seed=1)
    iguais.append(np.array_equal(a["arquivo_F"], b["arquivo_F"]))
resultado("S1 sem filtro = A", all(iguais), f"f1, f20, f46 (D = 10): avaliações idênticas? {iguais}")

# ---------------------------------------------------------------------------
log("")
log("S2 — Orçamento exato (30 x D), conferido pelo COCO")
contagens = {}


def _b(pr, orc, seed):
    r = rodar_nsga2_surrogate(pr, tam_pop=20, n_candidatos=100, orcamento=orc, seed=seed)
    contagens[(pr["coco"].id_function, pr["n_var"])] = r["avaliacoes"]


pasta = rodar_no_bbob(_b, "teste_S2", funcoes=[1, 46], dimensoes=P["dimensoes"], instancias=[1],
                      orcamento=orcamento, seed=lambda i: i, progresso=False)
coco = {(r["funcao"], r["dimensao"]): r["avaliacoes"] for r in ler_resultados_finais(pasta)}
shutil.rmtree(pasta)
log(f"variante B: {sorted(contagens.items())}")
log(f"COCO:       {sorted(coco.items())}")
resultado("S2 orçamento", coco == contagens and all(v == orcamento(k[1]) for k, v in coco.items()),
          "critério: as duas contagens batem e são iguais a 30 x D")

# ---------------------------------------------------------------------------
log("")
log("S3 — Reprodutibilidade")
pr = problema(20, 10)
r1 = rodar_nsga2_surrogate(pr, n_candidatos=100, orcamento=300, seed=7)
r2 = rodar_nsga2_surrogate(pr, n_candidatos=100, orcamento=300, seed=7)
r3 = rodar_nsga2_surrogate(pr, n_candidatos=100, orcamento=300, seed=8)
igual = np.array_equal(r1["arquivo_F"], r2["arquivo_F"])
diferente = not np.array_equal(r1["arquivo_F"], r3["arquivo_F"])
resultado("S3 reprodutibilidade", igual and diferente,
          f"seed 7 x seed 7 idênticos? {igual} | seed 7 x seed 8 diferentes? {diferente}")

# ---------------------------------------------------------------------------
log("")
log("S4 — Surrogate perfeito (oráculo) x variante A, 55 funções, D = 10, instância 1")
copias = cocoex.Suite("bbob-biobj", "", "")


def _oraculo(pr_, orc, seed):
    c = pr_["coco"]
    copia = obter_problema_bbob(copias.get_problem_by_function_dimension_instance(
        c.id_function, c.dimension, c.id_instance))
    rodar_nsga2_surrogate(pr_, n_candidatos=100, orcamento=orc, seed=seed,
                          surrogate=SurrogateOraculo(copia["funcao"]))


cfg = dict(funcoes=P["funcoes"], dimensoes=[10], instancias=[1], orcamento=orcamento,
           seed=lambda i: i, progresso=False)
pa = rodar_no_bbob(lambda p_, o, s: rodar_nsga2(p_, tam_pop=20, orcamento=o, seed=s), "teste_S4_A", **cfg)
po = rodar_no_bbob(_oraculo, "teste_S4_oraculo", **cfg)
ra = {r["funcao"]: r["delta_hv"] for r in ler_resultados_finais(pa)}
ro = {r["funcao"]: r["delta_hv"] for r in ler_resultados_finais(po)}
shutil.rmtree(pa); shutil.rmtree(po)
frac = np.mean([ro[f] < ra[f] for f in ra])
log(f"mediana A {np.median(list(ra.values())):.3f} | mediana B com oráculo "
    f"{np.median(list(ro.values())):.3f} | oráculo melhor em {100 * frac:.0f}% das funções")
resultado("S4 oráculo", frac >= 0.8, "critério: com previsões perfeitas, B vence A em pelo menos 80% das funções")

# ---------------------------------------------------------------------------
log("")
log("S5 — O Random Forest aprende (tau de Kendall entre previsto e real dos escolhidos)")
taus = []
for f in range(1, 56, 6):      # 10 funções espalhadas pelos grupos
    r = rodar_nsga2_surrogate(problema(f, 10), n_candidatos=100, orcamento=300, seed=1)
    taus += [np.nanmean(h["tau"]) for h in r["historico"] if h["tau"] is not None]
taus = np.array(taus)
log(f"tau médio {np.nanmean(taus):.2f} | gerações com tau > 0: {100 * np.mean(taus > 0):.0f}% "
    f"({len(taus)} gerações em 10 funções)")
resultado("S5 o modelo aprende", np.nanmean(taus) > 0.2 and np.mean(taus > 0) >= 0.8,
          "critério: tau médio > 0,2 e positivo em pelo menos 80% das gerações (acaso = 0)")

# ---------------------------------------------------------------------------
log("")
log(f"RESUMO: {sum(ok.values())}/{len(ok)} testes da variante B passaram.")
with open("resultados/relatorio_testes_surrogate.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(linhas) + "\n")
