"""
analise_c.py — Fase 5: análise da variante C (depois de experimento_c.py).

Rode com:   python analise_c.py        (segundos)

Usa as variantes C que existirem (C_Claude, C_Aleat, C_Perturb), lidas de
resultados/finais_<nome>.csv ou, na falta dele, de exdata/<nome>, e
compara com A e B da Fase 4 (4. comparacao_ab/resultados/ab_finais.csv), nas
MESMAS execuções (função, dimensão, instância; mesmas seeds).

Perguntas:
  1. C é melhor que B?                    (Wilcoxon pareado, % de vitórias)
  2. O ganho é do LLM ou só de ter mais candidatos? (Claude x controles falsos)
  3. Em que tipos de função o LLM ajuda?  (por grupo)
  4. O LLM funciona como gerador?          (% de respostas válidas, % das propostas
                                            escolhidas pelo RF, tempo por chamada)

Saídas em resultados/:
  c_resumo.txt           todas as tabelas
  c_finais.csv           delta_HV final de cada execução (A, B e as variantes C)
  L1_grupos_c.png        mediana do delta_HV por grupo de funções, relativa a B
  L2_propostas_c.png     fração das avaliações que vieram de propostas do "LLM"
"""

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

import caminho_projeto
from coco_utils import ler_resultados_finais
from funcoes_bbob import grupo_da_funcao
from protocolo import LLM, N_CANDIDATOS_FASE3

PASTA = "resultados"
VARIANTES_C = ["C_Claude", "C_Perturb", "C_Aleat"]
NOMES = {"A_NSGA2": "A: NSGA-II", "B_NSGA+RF": "B: NSGA-II + RF",
         "C_Claude": "C: + Claude", "C_Perturb": "C: + falso (perturba)",
         "C_Aleat": "C: + falso (aleatório)"}
CORES = {"A_NSGA2": "#2a78d6", "B_NSGA+RF": "#eb6834", "C_Claude": "#1f9e6e",
         "C_Perturb": "#8e5bc9", "C_Aleat": "#8a8f98"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#9a9a9a", "font.size": 10})
linhas = []


def log(msg=""):
    print(msg)
    linhas.append(msg)


def carregar():
    arq = os.path.join(caminho_projeto.PASTA_COMPARACAO, PASTA, "ab_finais.csv")
    if not os.path.exists(arq):
        raise SystemExit(f"Falta {arq}: rode antes a Fase 4 (experimento_ab.py e analise_ab.py).")
    ab = {}
    with open(arq, encoding="utf-8") as f:
        for l in csv.DictReader(f):
            ab[(int(l["funcao"]), int(l["dimensao"]), int(l["instancia"]))] = dict(
                A_NSGA2=float(l["A_NSGA2"]), B_NSGA2=float(l["B_NSGA+RF"]))
    # Cada variante C vem de resultados/finais_<nome>.csv (gravado e ATUALIZADO pelo
    # experimento_c.py; tem todas as dimensões já rodadas) ou, se ele não existir, da
    # pasta exdata/<nome> (dados do COCO, que não vão no zip).
    dados = {}
    for v in VARIANTES_C:
        pasta = os.path.join("exdata", v)
        arq_v = os.path.join(PASTA, f"finais_{v}.csv")
        if os.path.exists(arq_v):
            with open(arq_v, encoding="utf-8") as f:
                dados[v] = {(int(l["funcao"]), int(l["dimensao"]), int(l["instancia"])):
                            float(l["delta_hv"]) for l in csv.DictReader(f)}
        elif os.path.isdir(pasta):
            dados[v] = {(l["funcao"], l["dimensao"], l["instancia"]): l["delta_hv"]
                        for l in ler_resultados_finais(pasta)}
    if not dados:
        raise SystemExit("Nenhuma variante C em exdata/. Rode antes: python experimento_c.py --llm ...")
    return ab, dados


def comparar(x, y):
    """(mediana de x - y, % das execuções em que x < y, p do Wilcoxon pareado)."""
    dif = x - y
    p = wilcoxon(x, y).pvalue if np.any(dif != 0) else 1.0
    return np.median(dif), np.mean(x < y), p


def estatisticas_llm(v, d):
    """Somas das estatísticas do LLM nas execuções de dimensão d (None se não houver)."""
    arq = os.path.join(PASTA, f"execucoes_{v}.csv")
    if not os.path.exists(arq):
        return None
    with open(arq, encoding="utf-8") as f:
        L = [l for l in csv.DictReader(f) if int(l["dimensao"]) == d]
    if not L:
        return None
    s = {k: sum(float(l[k]) for l in L) for k in L[0] if k not in ("algoritmo",)}
    s["n"] = len(L)
    s["frac_por_execucao"] = [float(l["propostas_avaliadas"]) / float(l["avaliacoes_apos_inicial"])
                              for l in L]
    return s


def main():
    os.makedirs(PASTA, exist_ok=True)
    ab, dados = carregar()
    grupos = grupo_da_funcao()
    dims = sorted({k[1] for v in dados.values() for k in v})

    # delta_HV final de cada execução (vazio onde a variante não rodou)
    todas = sorted(set(k for v in dados.values() for k in v) & set(ab))
    vs_todas = [v for v in VARIANTES_C if v in dados]
    with open(os.path.join(PASTA, "c_finais.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["funcao", "dimensao", "instancia", "A_NSGA2", "B_NSGA+RF"] + vs_todas)
        for k in todas:
            w.writerow(list(k) + [f"{ab[k]['A_NSGA2']:.6g}", f"{ab[k]['B_NSGA2']:.6g}"]
                       + [f"{dados[v][k]:.6g}" if k in dados[v] else "" for v in vs_todas])

    log("FASE 5 — VARIANTE C (NSGA-II + Random Forest + LLM)")
    log(f"Dimensões com resultados: {', '.join(map(str, dims))}. Em cada dimensão, só as execuções que")
    log("todas as variantes daquela dimensão têm (mesma função, instância e seed). Menor delta_HV = melhor.")

    por_dim = {}
    for d in dims:
        vs = [v for v in VARIANTES_C if v in dados and any(k[1] == d for k in dados[v])]
        chaves = sorted(set.intersection(*(set(k for k in dados[v] if k[1] == d) for v in vs)) & set(ab))
        tab = {"A_NSGA2": np.array([ab[k]["A_NSGA2"] for k in chaves]),
               "B_NSGA+RF": np.array([ab[k]["B_NSGA2"] for k in chaves])}
        for v in vs:
            tab[v] = np.array([dados[v][k] for k in chaves])
        funcoes = sorted({k[0] for k in chaves})
        por_dim[d] = (chaves, tab, vs, funcoes)
        algs = ["A_NSGA2", "B_NSGA+RF"] + vs

        log("\n" + "=" * 78)
        log(f"D = {d}: {len(chaves)} execuções pareadas ({len(funcoes)} funções x "
            f"{len({k[2] for k in chaves})} instâncias)")
        log("=" * 78)
        log("1. delta_HV final")
        log(f"{'':26}{'mediana':>9}{'média':>9}")
        for a in algs:
            log(f"{NOMES[a]:26}{np.median(tab[a]):9.4f}{np.mean(tab[a]):9.4f}")

        log("\n2. Comparações pareadas (Wilcoxon; 'vence' = delta_HV menor na mesma execução)")
        log(f"{'':44}{'mediana da dif.':>16}{'vence':>8}{'p':>10}")
        pares = [(v, "B_NSGA+RF") for v in vs] + [(v, "A_NSGA2") for v in vs]
        if "C_Claude" in vs:
            pares += [("C_Claude", v) for v in vs if v != "C_Claude"]
        for x, y in pares:
            dd, ganha, p = comparar(tab[x], tab[y])
            log(f"{NOMES[x] + ' x ' + NOMES[y]:44}{dd:16.4f}{ganha:8.0%}{p:10.2g}")

        log("\n3. Por grupo de funções (mediana do delta_HV; entre parênteses, % de vitórias sobre B)")
        log(f"{'função':>7} {'grupo':<46}{'B':>8}" + "".join(f"{v:>18}" for v in vs))
        for f in funcoes:
            idx = [i for i, k in enumerate(chaves) if k[0] == f]
            b = tab["B_NSGA+RF"][idx]
            txt = f"{'f%02d' % f:>7} {grupos[f]:<46}{np.median(b):8.3f}"
            for v in vs:
                c = tab[v][idx]
                txt += f"{np.median(c):10.3f} ({np.mean(c < b):4.0%})"
            log(txt)

        log("\n4. O LLM como gerador de candidatos")
        for v in vs:
            s = estatisticas_llm(v, d)
            if s is None:
                continue
            pedidos = s["chamadas"] * LLM["n_propostas"]
            novas = s["chamadas"] - s["do_cache"]
            t = f"{s['tempo_llm_s'] / novas:.1f} s" if novas else "—"
            log(f"{NOMES[v]}: {s['chamadas']:.0f} chamadas ({s['do_cache']:.0f} do cache, "
                f"{s['falhas']:.0f} falhas) | válidas {s['validos'] / max(pedidos, 1):.0%} das pedidas, "
                f"corrigidas {s['corrigidos']:.0f}, descartadas {s['invalidos']:.0f} | propostas "
                f"avaliadas: {s['propostas_avaliadas'] / s['avaliacoes_apos_inicial']:.0%} das avaliações | "
                f"tempo por chamada nova: {t}")

    with open(os.path.join(PASTA, "c_resumo.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")

    # L1: mediana por função, relativa a B (abaixo de 1 = melhor que B), um painel por dimensão
    fig, axes = plt.subplots(len(dims), 1, figsize=(10, 3.4 * len(dims)), squeeze=False)
    for ax, d in zip(axes[:, 0], dims):
        chaves, tab, vs, funcoes = por_dim[d]
        larg = 0.8 / len(vs)
        xs = np.arange(len(funcoes))
        topo = 1.0
        for j, v in enumerate(vs):
            rel = []
            for f in funcoes:
                idx = [i for i, k in enumerate(chaves) if k[0] == f]
                mb = np.median(tab["B_NSGA+RF"][idx])
                rel.append(np.median(tab[v][idx]) / mb if mb > 0 else np.nan)
            topo = max(topo, np.nanmax(rel))
            ax.bar(xs + (j - (len(vs) - 1) / 2) * larg, rel, width=larg, color=CORES[v], label=NOMES[v])
        ax.axhline(1, color=CORES["B_NSGA+RF"], lw=1.2, ls="--", label="B (referência = 1)")
        ax.set_xticks(xs, [f"f{f:02d}" for f in funcoes])
        ax.set_ylabel("mediana / mediana de B")
        ax.set_ylim(0, topo * 1.2)
        ax.set_title(f"D = {d}", loc="left", fontsize=10)
        ax.legend(frameon=False, fontsize=8, ncol=len(vs) + 1, loc="upper center")
    fig.suptitle("L1 — Variante C relativa a B, por função (abaixo de 1 = melhor que B)", x=0.01,
                 ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(PASTA, "L1_grupos_c.png"), dpi=150)
    plt.close(fig)

    # L2: fração das avaliações que vieram das propostas do LLM (por execução), por dimensão
    caixas, rotulos = [], []
    for v in VARIANTES_C:
        for d in dims:
            s = estatisticas_llm(v, d) if v in dados else None
            if s is not None:
                caixas.append(s["frac_por_execucao"])
                rotulos.append(f"{NOMES[v]}, D = {d}")
    if caixas:
        fig, ax = plt.subplots(figsize=(7, 1.0 + 0.45 * len(caixas)))
        ax.boxplot(caixas[::-1], orientation="horizontal", widths=0.5, medianprops=dict(color="black"))
        ax.set_yticks(range(1, len(caixas) + 1), rotulos[::-1])
        cego = LLM["n_propostas"] / (LLM["n_propostas"] + N_CANDIDATOS_FASE3)
        ax.axvline(cego, color="#9a9a9a", ls=":", lw=1)
        ax.text(cego, 0.4, f" escolha às cegas ({LLM['n_propostas']}/"
                f"{LLM['n_propostas'] + N_CANDIDATOS_FASE3})", fontsize=8, color="#666")
        ax.set_xlim(0, 1)
        ax.set_xlabel("fração das avaliações reais gastas em propostas do LLM")
        ax.set_title("L2 — Quanto o Random Forest aproveita das propostas", loc="left", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(PASTA, "L2_propostas_c.png"), dpi=150)
        plt.close(fig)
    print(f"\nSalvo em {PASTA}/: c_resumo.txt, c_finais.csv, L1_grupos_c.png, L2_propostas_c.png")


if __name__ == "__main__":
    main()
