"""
analise_ab.py — Fase 4: análise da comparação A x B (depois de experimento_ab.py).

Rode com:   python analise_ab.py           (~3 min; o cocopp é a parte lenta)

Saídas em resultados/:
  ab_resumo.txt                 todas as tabelas (por dimensão, por grupo, por função,
                                economia de avaliações, tempo, surrogate)
  ab_finais.csv                 delta_HV final de cada execução (A, B, aleatória)
  E1_ecdf_05D/10D/20D.png       curvas ECDF oficiais do COCO (A, B, aleatória, best 2016)
  E2_convergencia_ab.png        mediana do delta_HV ao longo do orçamento
  E3_grupos_ab.png              A x B por grupo de funções (D = 10)
  E4_economia_avaliacoes.png    avaliações que B precisa para chegar à qualidade final de A
  E5_tau_surrogate.png          qualidade da previsão do Random Forest ao longo das gerações
"""

import csv
import glob
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

import caminho_projeto  # noqa: F401
from coco_utils import ler_resultados_finais
from funcoes_bbob import grupo_da_funcao
from protocolo import PROTOCOLO_BBOB as P, orcamento

NOMES = {"A_NSGA2": "A: NSGA-II", "B_NSGA+RF": "B: NSGA-II + RF", "Aleatoria": "Busca aleatória"}
CORES = {"A_NSGA2": "#2a78d6", "B_NSGA+RF": "#eb6834", "Aleatoria": "#8a8f98"}
PASTA = "resultados"
DIMS = P["dimensoes"]
_NOME_DAT = re.compile(r"bbob-biobj_f(\d+)_d(\d+)_hyp\.dat$")
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#9a9a9a", "font.size": 10})
linhas = []


def log(msg=""):
    print(msg)
    linhas.append(msg)


def trajetorias(alg):
    """{(funcao, dimensao, instancia): [(avaliacao, delta_hv), ...]} (o COCO grava
    uma linha cada vez que o indicador melhora)."""
    res = {}
    for raiz, _, arquivos in os.walk(os.path.join("exdata", alg)):
        for nome in arquivos:
            m = _NOME_DAT.search(nome)
            if not m:
                continue
            f, d = int(m.group(1)), int(m.group(2))
            inst, atual = None, None
            for linha in open(os.path.join(raiz, nome), encoding="utf-8"):
                if linha.startswith("% instance"):
                    if inst is not None:
                        res[(f, d, inst)] = atual
                    inst, atual = int(linha.split("=")[1].split(",")[0]), []
                elif not linha.startswith("%") and linha.strip():
                    a, v = linha.split()[:2]
                    atual.append((int(a), float(v)))
            if inst is not None:
                res[(f, d, inst)] = atual
    return res


def valor_em(traj, aval):
    v = np.nan
    for a, x in traj:
        if a > aval:
            break
        v = x
    return v


def primeira_vez(traj, alvo):
    """Primeira avaliação em que o indicador fica <= alvo (None se nunca)."""
    for a, x in traj:
        if x <= alvo:
            return a
    return None


# ---------------------------------------------------------------------------
# 1) Resultados finais
# ---------------------------------------------------------------------------
fin = {alg: {(r["funcao"], r["dimensao"], r["instancia"]): r["delta_hv"]
             for r in ler_resultados_finais(os.path.join("exdata", alg))} for alg in NOMES}
n_esp = len(P["funcoes"]) * len(DIMS) * len(P["instancias"])
for alg, r in fin.items():
    assert len(r) == n_esp, f"{alg}: esperava {n_esp} execuções, li {len(r)}"
chaves = sorted(fin["A_NSGA2"])
with open(f"{PASTA}/ab_finais.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["funcao", "dimensao", "instancia"] + list(NOMES))
    for k in chaves:
        w.writerow(list(k) + [f"{fin[a][k]:.6g}" for a in NOMES])

A = fin["A_NSGA2"]
B = fin["B_NSGA+RF"]
R = fin["Aleatoria"]

log("=" * 78)
log(f"FASE 4 — Comparação A x B: {len(P['funcoes'])} funções x D = {DIMS} x "
    f"{len(P['instancias'])} instâncias = {n_esp} execuções por algoritmo")
log(f"Orçamento {P['orcamento_por_dimensao']} x D | população {P['tam_pop']} | "
    f"amostra inicial {P['n_inicial']} | seeds = instâncias (iguais para A e B)")
log("=" * 78)

# ---------------------------------------------------------------------------
# 2) Por dimensão
# ---------------------------------------------------------------------------
log("")
log("delta_HV final: mediana (quartis 25%–75%); menor é melhor")
log(f"{'D':>3} | {'orç.':>4} | {'A: NSGA-II':>22} | {'B: NSGA-II + RF':>22} | {'Aleatória':>9} | "
    f"{'B melhor':>8} | {'Wilcoxon p':>10} | {'A ≤ 0,1':>7} | {'B ≤ 0,1':>7}")
resumo_dim = {}
for d in DIMS:
    ks = [k for k in chaves if k[1] == d]
    a = np.array([A[k] for k in ks])
    b = np.array([B[k] for k in ks])
    r = np.array([R[k] for k in ks])
    p = wilcoxon(b, a).pvalue
    resumo_dim[d] = dict(a=np.median(a), b=np.median(b), r=np.median(r), vence=np.mean(b < a), p=p)
    q = lambda x: f"{np.median(x):.3f} ({np.percentile(x, 25):.3f}–{np.percentile(x, 75):.3f})"
    log(f"{d:>3} | {orcamento(d):>4} | {q(a):>22} | {q(b):>22} | {np.median(r):9.3f} | "
        f"{100 * np.mean(b < a):7.0f}% | {p:10.1e} | {100 * np.mean(a <= 0.1):6.0f}% | "
        f"{100 * np.mean(b <= 0.1):6.0f}%")
a_all = np.array([A[k] for k in chaves])
b_all = np.array([B[k] for k in chaves])
log(f"Todas as dimensões: B melhor em {100 * np.mean(b_all < a_all):.0f}% das {len(chaves)} execuções; "
    f"Wilcoxon pareado p = {wilcoxon(b_all, a_all).pvalue:.1e}; mediana da diferença (B - A) = "
    f"{np.median(b_all - a_all):+.3f}")

# Instâncias de ajuste (1 a 5, usadas nas decisões da Fase 3) x instâncias novas (6 a 15)
log("")
log("Instâncias de ajuste (1 a 5) x instâncias novas (6 a 15): a vantagem de B se mantém?")
for nome, insts in (("ajuste 1-5", range(1, 6)), ("novas 6-15", range(6, 16))):
    for d in DIMS:
        ks = [k for k in chaves if k[1] == d and k[2] in insts]
        a = np.array([A[k] for k in ks])
        b = np.array([B[k] for k in ks])
        log(f"  {nome}, D = {d:>2}: A {np.median(a):.3f} | B {np.median(b):.3f} | B melhor em "
            f"{100 * np.mean(b < a):3.0f}% | p = {wilcoxon(b, a).pvalue:.1e}")

# ---------------------------------------------------------------------------
# 3) Por função (mediana das 15 instâncias) e por grupo
# ---------------------------------------------------------------------------
log("")
log("Por função: em quantas das 55 funções a mediana de B é menor que a de A")
for d in DIMS:
    melhor = sum(np.median([B[(f, d, i)] for i in P["instancias"]]) <
                 np.median([A[(f, d, i)] for i in P["instancias"]]) for f in P["funcoes"])
    log(f"  D = {d:>2}: B melhor em {melhor} de 55 funções")

gr = grupo_da_funcao()
ordem_grupos = list(dict.fromkeys(gr[f] for f in P["funcoes"]))
log("")
log("Por grupo de funções: mediana de delta_HV (A | B | % de execuções em que B é melhor)")
por_grupo = {}
for d in DIMS:
    log(f"  D = {d}")
    for g in ordem_grupos:
        ks = [k for k in chaves if k[1] == d and gr[k[0]] == g]
        a = np.array([A[k] for k in ks])
        b = np.array([B[k] for k in ks])
        por_grupo[(d, g)] = (np.median(a), np.median(b), np.mean(b < a))
        log(f"    {g:<48} A {np.median(a):6.3f} | B {np.median(b):6.3f} | {100 * np.mean(b < a):4.0f}%")

# ---------------------------------------------------------------------------
# 4) Economia de avaliações: quando B atinge a qualidade final de A?
# ---------------------------------------------------------------------------
TA = trajetorias("A_NSGA2")
TB = trajetorias("B_NSGA+RF")
log("")
log("Economia de avaliações: para cada execução, a primeira avaliação em que B atinge o")
log("delta_HV FINAL de A (mesma função, dimensão e instância), em % do orçamento")
economia = {}
for d in DIMS:
    ks = [k for k in chaves if k[1] == d]
    fr = []
    for k in ks:
        t = primeira_vez(TB[k], A[k])
        fr.append(np.nan if t is None else t / orcamento(d))
    fr = np.array(fr)
    economia[d] = fr
    ok = fr[~np.isnan(fr)]
    log(f"  D = {d:>2}: B chega lá em {100 * len(ok) / len(fr):.0f}% das execuções; nelas, "
        f"mediana de {100 * np.median(ok):.0f}% do orçamento ({np.median(ok) * orcamento(d):.0f} de "
        f"{orcamento(d)} avaliações)")

# ---------------------------------------------------------------------------
# 5) Tempo de execução
# ---------------------------------------------------------------------------
log("")
log("Tempo médio por execução (s) — custo computacional do surrogate")
tempos = defaultdict(list)
for l in csv.DictReader(open(f"{PASTA}/execucoes_ab.csv", encoding="utf-8")):
    tempos[(l["algoritmo"], int(l["dimensao"]))].append(float(l["tempo_s"]))
for d in DIMS:
    ta, tb = np.mean(tempos[("A_NSGA2", d)]), np.mean(tempos[("B_NSGA+RF", d)])
    log(f"  D = {d:>2}: A {ta:6.3f} s | B {tb:6.2f} s ({tb / ta:.0f}x)")

# ---------------------------------------------------------------------------
# 6) Qualidade do surrogate (tau de Kendall entre previsto e real dos escolhidos)
# ---------------------------------------------------------------------------
tau = defaultdict(list)
aval_ger = defaultdict(list)
for l in csv.DictReader(open(f"{PASTA}/surrogate_tau.csv", encoding="utf-8")):
    v = np.nanmean([float(l["tau_f1"]), float(l["tau_f2"])])
    tau[(int(l["dimensao"]), int(l["geracao"]))].append(v)
    aval_ger[(int(l["dimensao"]), int(l["geracao"]))].append(int(l["avaliacoes"]))
log("")
log("Qualidade da previsão do Random Forest (tau de Kendall; 1 = ordem perfeita, 0 = acaso)")
for d in DIMS:
    gs = sorted(g for (dd, g) in tau if dd == d)
    todos = np.concatenate([tau[(d, g)] for g in gs])
    log(f"  D = {d:>2}: média {np.nanmean(todos):.2f} | 1ª geração {np.nanmean(tau[(d, gs[0])]):.2f} | "
        f"última {np.nanmean(tau[(d, gs[-1])]):.2f} | tau > 0 em {100 * np.nanmean(todos > 0):.0f}% das gerações")

with open(f"{PASTA}/ab_resumo.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(linhas) + "\n")

# ---------------------------------------------------------------------------
# Gráficos
# ---------------------------------------------------------------------------
# E2: convergência
fig, axes = plt.subplots(1, len(DIMS), figsize=(4.2 * len(DIMS), 3.8), sharey=True)
trajs = {"A_NSGA2": TA, "B_NSGA+RF": TB, "Aleatoria": trajetorias("Aleatoria")}
for ax, d in zip(axes, DIMS):
    pontos = np.unique(np.linspace(d, orcamento(d), 60).astype(int))
    fim = {}
    for alg in ("Aleatoria", "A_NSGA2", "B_NSGA+RF"):
        M = np.array([[valor_em(t, a) for a in pontos]
                      for k, t in trajs[alg].items() if k[1] == d])
        med = np.nanmedian(M, axis=0)
        x = pontos / d
        ax.fill_between(x, np.nanpercentile(M, 25, axis=0), np.nanpercentile(M, 75, axis=0),
                        color=CORES[alg], alpha=0.12, lw=0)
        ax.plot(x, med, color=CORES[alg], lw=2, label=NOMES[alg])
        fim[alg] = med[-1]
    # rótulos no fim das curvas, afastados se ficarem próximos
    ya, yb = fim["A_NSGA2"], fim["B_NSGA+RF"]
    sep = 1.09 if abs(np.log(ya / yb)) < 0.15 else 1.0
    for alg, y in (("Aleatoria", fim["Aleatoria"]), ("A_NSGA2", ya * sep if ya >= yb else ya / sep),
                   ("B_NSGA+RF", yb / sep if ya >= yb else yb * sep)):
        ax.text(P["orcamento_por_dimensao"] + 0.4, y, f"{fim[alg]:.2f}", va="center", fontsize=9,
                color=CORES[alg])
    ax.set_title(f"D = {d}  (orçamento {orcamento(d)})")
    ax.set_xlabel("avaliações reais / D")
    ax.set_xlim(0, P["orcamento_por_dimensao"] + 5)
    ax.set_yscale("log")
    ax.set_yticks([0.1, 0.2, 0.3, 0.5, 1.0])
    ax.set_yticklabels(["0.1", "0.2", "0.3", "0.5", "1"])
axes[0].set_ylabel("delta_HV do COCO (mediana; menor é melhor)")
axes[0].legend(frameon=False, loc="upper right")
fig.suptitle("A x B: 55 funções x 15 instâncias por dimensão (faixa = quartis 25%–75%)", y=1.02)
fig.tight_layout()
fig.savefig(f"{PASTA}/E2_convergencia_ab.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# E3: por grupo (D = 10)
d = 10
ordem = sorted(ordem_grupos, key=lambda g: por_grupo[(d, g)][0])
fig, ax = plt.subplots(figsize=(9, 6.2))
y = np.arange(len(ordem))[::-1]
for yi, g in zip(y, ordem):
    a, b, _ = por_grupo[(d, g)]
    ax.plot([a, b], [yi, yi], color="#c9ced6", lw=2, zorder=1)
ax.scatter([por_grupo[(d, g)][0] for g in ordem], y, s=110, facecolor="none",
           edgecolor=CORES["A_NSGA2"], linewidth=2.2, zorder=4, label=NOMES["A_NSGA2"])
ax.scatter([por_grupo[(d, g)][1] for g in ordem], y, s=70, color=CORES["B_NSGA+RF"], zorder=3,
           edgecolor="white", linewidth=1.5, label=NOMES["B_NSGA+RF"])
ax.set_yticks(y)
ax.set_yticklabels(ordem)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.grid(axis="y", visible=False)
ax.set_xlim(0, max(max(v[:2]) for v in por_grupo.values()) * 1.15)
ax.set_xlabel("delta_HV final, mediana (menor é melhor)")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
fig.tight_layout()
fig.savefig(f"{PASTA}/E3_grupos_ab.png", dpi=150)
plt.close(fig)

# E4: economia de avaliações
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for d, cor in zip(DIMS, ("#2a78d6", "#eb6834", "#1baf7a")):
    fr = economia[d]
    xs = np.linspace(0, 1, 101)
    ys = [np.mean(fr <= x) for x in xs]          # nan conta como "não atingiu"
    ax.plot(100 * xs, 100 * np.array(ys), color=cor, lw=2, label=f"D = {d}")
ax.axvline(100, color="#8a8a8a", lw=1, ls="--")
ax.set_xlim(0, 105)
ax.legend(frameon=False, loc="upper left")
ax.set_ylim(0, 100)
ax.set_xlabel("% do orçamento gasto pela variante B")
ax.set_ylabel("% das execuções em que B já atingiu\na qualidade final de A")
ax.set_title("Quanto do orçamento B precisa para chegar onde A termina", fontsize=11)
fig.tight_layout()
fig.savefig(f"{PASTA}/E4_economia_avaliacoes.png", dpi=150)
plt.close(fig)

# E5: tau ao longo das avaliações
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for d, cor in zip(DIMS, ("#2a78d6", "#eb6834", "#1baf7a")):
    gs = sorted(g for (dd, g) in tau if dd == d)
    xs = [np.mean(aval_ger[(d, g)]) for g in gs]
    ys = [np.nanmean(tau[(d, g)]) for g in gs]
    ax.plot(np.array(xs) / d, ys, color=cor, lw=2, marker="o", ms=3)
    ax.text(xs[-1] / d + 0.5, ys[-1], f"D = {d}", va="center", fontsize=9, color=cor)
ax.axhline(0, color="#8a8a8a", lw=1)
ax.set_ylim(-0.05, 1)
ax.set_xlim(0, P["orcamento_por_dimensao"] + 4)
ax.set_xlabel("avaliações reais / D")
ax.set_ylabel("tau de Kendall médio\n(previsto x real dos 20 escolhidos)")
ax.set_title("O Random Forest acerta a ordem dos candidatos (0 = acaso, 1 = perfeito)", fontsize=11)
fig.tight_layout()
fig.savefig(f"{PASTA}/E5_tau_surrogate.png", dpi=150)
plt.close(fig)

# E1: ECDF do COCO (cocopp)
print("Gerando a análise do cocopp (alguns minutos)...")
if os.path.exists("ppdata"):
    shutil.rmtree("ppdata")
subprocess.run([sys.executable, "-m", "cocopp", "-o", "ppdata", "exdata/A_NSGA2",
                "exdata/B_NSGA+RF", "exdata/Aleatoria"],
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
import cairosvg
for d in DIMS:
    achados = glob.glob(f"ppdata/**/pprldmany_{d:02d}D_noiselessall.svg", recursive=True)
    if achados:
        cairosvg.svg2png(url=achados[0], write_to=f"{PASTA}/E1_ecdf_{d:02d}D.png", output_width=900)
print("Pronto. Tabelas em resultados/ab_resumo.txt; análise completa em ppdata/index.html")
