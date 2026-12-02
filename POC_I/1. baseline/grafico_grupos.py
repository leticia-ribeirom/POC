"""
grafico_grupos.py — Gráfico G1: resultado do baseline por grupo de funções (D = 10).

Rode com:   python grafico_grupos.py      (depois de experimento_baseline.py)
Lê resultados/bbob_finais.csv e salva resultados/G1_grupos_bbob.png.

Para cada um dos 15 grupos de dificuldade do bbob-biobj, mostra a mediana do
delta_HV final (menor é melhor) do NSGA-II e da busca aleatória, em D = 10.
"""

import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import caminho_benchmark  # noqa: F401  (acha a pasta do benchmark)
from funcoes_bbob import grupo_da_funcao

D = 10
AZUL, LARANJA = "#2a78d6", "#eb6834"
grupos_f = grupo_da_funcao()
vals = defaultdict(lambda: {"NSGA-II": [], "Aleatoria": []})
with open("resultados/bbob_finais.csv", encoding="utf-8") as f:
    for linha in csv.DictReader(f):
        if int(linha["dimensao"]) == D:
            vals[grupos_f[int(linha["funcao"])]][linha["algoritmo"]].append(float(linha["delta_hv"]))

med = {g: (np.median(v["NSGA-II"]), np.median(v["Aleatoria"])) for g, v in vals.items()}
ordem = sorted(med, key=lambda g: med[g][0])          # do mais fácil ao mais difícil

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "font.size": 10})
fig, ax = plt.subplots(figsize=(9, 6.2))
y = np.arange(len(ordem))[::-1]
for yi, g in zip(y, ordem):
    a, b = med[g]
    ax.plot([a, b], [yi, yi], color="#c9ced6", lw=2, zorder=1)
ax.scatter([med[g][1] for g in ordem], y, s=70, color=LARANJA, zorder=2,
           edgecolor="white", linewidth=1.5, label="Busca aleatória")
ax.scatter([med[g][0] for g in ordem], y, s=70, color=AZUL, zorder=3,
           edgecolor="white", linewidth=1.5, label="NSGA-II (baseline)")
ax.set_yticks(y)
ax.set_yticklabels(ordem)
ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color="#e6e6e6", lw=0.6)
ax.set_axisbelow(True)
ax.set_xlim(0, 0.85)
ax.set_xlabel("delta_HV final, mediana (menor é melhor)")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
# rótulos diretos na primeira linha
a, b = med[ordem[0]]
ax.text(a, y[0] + 0.45, f"{a:.2f}", ha="center", fontsize=9, color="#333")
ax.text(b, y[0] + 0.45, f"{b:.2f}", ha="center", fontsize=9, color="#333")
fig.tight_layout()
fig.savefig("resultados/G1_grupos_bbob.png", dpi=150)
print("salvo em resultados/G1_grupos_bbob.png")
