"""
grafico_fase3.py — Gráficos da Fase 3, a partir das tabelas em resultados/.

Rode com:   python grafico_fase3.py
  resultados/candidatos.txt        -> resultados/C1_candidatos.png
  resultados/amostra_inicial_b.txt -> resultados/C2_amostra_inicial_b.png
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CORES = ["#8a8f98", "#2a78d6", "#eb6834", "#1baf7a", "#7b5cd6"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#9a9a9a", "font.size": 10})


def ler_tabela(arquivo):
    linhas = open(arquivo, encoding="utf-8").read().splitlines()
    i = next(k for k, l in enumerate(linhas) if l.startswith("Mediana"))
    nomes = [c.strip() for c in linhas[i + 1].split("|")[1:]]
    dados = {}
    for l in linhas[i + 2:]:
        if not l.strip() or not l.strip()[0].isdigit():
            break
        partes = [p.strip() for p in l.split("|")]
        dados[int(partes[0])] = [float(v) for v in partes[1:]]
    return nomes, dados


def barras(arquivo, saida, titulo):
    nomes, dados = ler_tabela(arquivo)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    larg = 0.8 / len(nomes)
    xs = np.arange(len(dados))
    for j, (nome, cor) in enumerate(zip(nomes, CORES)):
        meds = [dados[d][j] for d in dados]
        b = ax.bar(xs + (j - (len(nomes) - 1) / 2) * larg, meds, larg * 0.92, color=cor, label=nome)
        for r, v in zip(b, meds):
            ax.text(r.get_x() + r.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center",
                    va="bottom", fontsize=7.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"D = {d}" for d in dados])
    ax.set_ylabel("delta_HV final (mediana; menor é melhor)")
    ax.set_ylim(0, max(max(v) for v in dados.values()) * 1.25)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=len(nomes), loc="upper left", fontsize=8.5)
    ax.set_title(titulo, fontsize=11)
    fig.tight_layout()
    fig.savefig(saida, dpi=150)
    plt.close(fig)
    print("salvo em", saida)


if __name__ == "__main__":
    if os.path.exists("resultados/candidatos.txt"):
        barras("resultados/candidatos.txt", "resultados/C1_candidatos.png",
               "Variante B: candidatos por geração (o Random Forest escolhe 20)")
    if os.path.exists("resultados/amostra_inicial_b.txt"):
        barras("resultados/amostra_inicial_b.txt", "resultados/C2_amostra_inicial_b.png",
               "Variante B: tamanho da amostra inicial")
