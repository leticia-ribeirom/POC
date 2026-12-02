"""
analise_final.py — Fase 6: comparação final A x B x C.

Rode com:   python analise_final.py        (~2 min; o cocopp é a parte lenta)

Não roda nenhum algoritmo nem chama o Claude: usa os dados do COCO que as Fases 4 e
5 já gravaram (exdata/). Compara, nas MESMAS execuções (mesma função, dimensão,
instância e seed):

  Aleatoria   busca aleatória (o piso)                       Fase 4
  A_NSGA2     variante A: NSGA-II                            Fase 4
  B_NSGA+RF   variante B: NSGA-II + Random Forest            Fase 4
  C_Claude    variante C: NSGA-II + Random Forest + Claude   Fase 5
  C_Perturb, C_Aleat   controles da variante C (LLM falso)   Fase 5 (só nas tabelas)

Escopo: o da variante C (2. benchmark/protocolo.py: FUNCOES_SUBCONJUNTO x
DIMENSOES_SUBCONJUNTO x 15 instâncias). A e B rodaram no protocolo completo; aqui
entram só as mesmas execuções da C.

Perguntas (as duas partes da hipótese):
  1. Qualidade melhor com o mesmo orçamento?   delta_HV final, Wilcoxon com Holm
  2. Mesma qualidade com menos avaliações?      em que avaliação C (e B) atinge o
                                                delta_HV final de A (e de B)
  + onde ajuda (grupos de funções), curvas ECDF do COCO e custo (tempo, chamadas).

Saídas em resultados/:
  final_resumo.txt              todas as tabelas
  final_finais.csv              delta_HV final de cada execução, todas as variantes
  F1_ecdf_<D>D.png              curvas ECDF oficiais do COCO (A, B, C, aleatória, best 2016)
  F2_convergencia.png           mediana do delta_HV ao longo do orçamento
  F3_grupos.png                 A, B e C por grupo de funções
  F4_economia.png               quanto do orçamento C e B precisam para chegar onde A (e B) termina
e ppdata/ (análise completa do cocopp: abra ppdata/index.html).
"""

import csv
import glob
import os
import re
import shutil
import subprocess
import sys

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

import caminho_projeto as cp
from coco_utils import ler_resultados_finais
from funcoes_bbob import grupo_da_funcao
from protocolo import (PROTOCOLO_BBOB as P, FUNCOES_SUBCONJUNTO, DIMENSOES_SUBCONJUNTO,
                       LLM, orcamento)

ORIGEM = {"Aleatoria": cp.PASTA_COMPARACAO, "A_NSGA2": cp.PASTA_COMPARACAO,
          "B_NSGA+RF": cp.PASTA_COMPARACAO, "C_Claude": cp.PASTA_LLM,
          "C_Perturb": cp.PASTA_LLM, "C_Aleat": cp.PASTA_LLM}
PRINCIPAIS = ["Aleatoria", "A_NSGA2", "B_NSGA+RF", "C_Claude"]
NOMES = {"Aleatoria": "Busca aleatória", "A_NSGA2": "A: NSGA-II", "B_NSGA+RF": "B: + RF",
         "C_Claude": "C: + RF + Claude", "C_Perturb": "C com falso (perturba)",
         "C_Aleat": "C com falso (aleatório)"}
CORES = {"Aleatoria": "#8a8f98", "A_NSGA2": "#2a78d6", "B_NSGA+RF": "#eb6834",
         "C_Claude": "#1f9e6e"}
FUNCOES, DIMS, INSTS = FUNCOES_SUBCONJUNTO, DIMENSOES_SUBCONJUNTO, P["instancias"]
PASTA = "resultados"
_DAT = re.compile(r"bbob-biobj_f(\d+)_d(\d+)")
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#9a9a9a", "font.size": 10})
linhas = []


def log(msg=""):
    print(msg)
    linhas.append(msg)


# ---------------------------------------------------------------------------
# Dados: cópia das pastas do COCO só com as execuções do escopo da variante C
# ---------------------------------------------------------------------------
def montar_subconjunto(alg):
    """Copia exdata/<alg> da Fase 4 ou 5 para exdata/<alg> aqui, só com as funções e
    dimensões do escopo (no .info e nos arquivos de dados). Assim o cocopp e as
    tabelas comparam exatamente as mesmas execuções."""
    origem = os.path.join(ORIGEM[alg], "exdata", alg)
    if not os.path.isdir(origem):
        raise SystemExit(
            f"Falta {origem}.\nOs dados brutos do COCO não vão no zip: recrie-os com "
            f"'python rodar_tudo.py --fase {4 if ORIGEM[alg] == cp.PASTA_COMPARACAO else 5}' "
            "(a Fase 5 refaz a variante C só do cache, sem chamar o Claude) ou copie a pasta exdata/.")
    destino = os.path.join("exdata", alg)
    if os.path.exists(destino):
        shutil.rmtree(destino)
    ok = lambda f, d: f in FUNCOES and d in DIMS
    for raiz, _, arquivos in os.walk(origem):
        rel = os.path.relpath(raiz, origem)
        if rel.split(os.sep)[0] == "archive":
            continue
        for a in arquivos:
            src = os.path.join(raiz, a)
            if a.endswith(".info"):
                texto = open(src, encoding="utf-8").read().splitlines()
                manter = [l for l in texto if not l.startswith("function")
                          or ok(int(l.split(",")[0].split("=")[1]), int(l.split(",")[1].split("=")[1]))]
                if any(l.startswith("function") for l in manter):
                    os.makedirs(os.path.join(destino, rel), exist_ok=True)
                    with open(os.path.join(destino, rel, a), "w", encoding="utf-8") as f:
                        f.write("\n".join(manter) + "\n")
            else:
                m = _DAT.search(a)
                if m and ok(int(m.group(1)), int(m.group(2))):
                    os.makedirs(os.path.join(destino, rel), exist_ok=True)
                    shutil.copy2(src, os.path.join(destino, rel, a))
    return destino


def trajetorias(pasta):
    """{(funcao, dimensao, instancia): [(avaliacao, delta_hv), ...]} lidos dos _hyp.dat
    (o COCO grava uma linha cada vez que o indicador melhora)."""
    res = {}
    for raiz, _, arquivos in os.walk(pasta):
        for nome in arquivos:
            m = re.search(r"bbob-biobj_f(\d+)_d(\d+)_hyp\.dat$", nome)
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
    for a, x in traj:
        if x <= alvo:
            return a
    return None


def holm(ps):
    """Correção de Holm para comparações múltiplas (p ajustados, mesma ordem)."""
    ordem = np.argsort(ps)
    m = len(ps)
    aj = np.empty(m)
    acum = 0.0
    for r, i in enumerate(ordem):
        acum = max(acum, min(1.0, (m - r) * ps[i]))
        aj[i] = acum
    return aj


def secao_dimensao(d, chaves, X, fin, T, algs, tempos_ab, ex_c, gr):
    """Tabelas de uma dimensão. Devolve o que os gráficos e o resumo precisam."""
    log("\n" + "=" * 80)
    log(f"D = {d}: {len(chaves)} execuções pareadas por variante; orçamento {orcamento(d)} avaliações")
    log("=" * 80)

    log("1. delta_HV final (menor é melhor): mediana (quartis 25%–75%) e média")
    for a in algs:
        x = X[a]
        log(f"   {NOMES[a]:<26} {np.median(x):.4f} ({np.percentile(x, 25):.3f}–"
            f"{np.percentile(x, 75):.3f})   média {np.mean(x):.4f}")

    log("\n2. Comparações pareadas (Wilcoxon; p ajustado por Holm nas três comparações principais)")
    pares = [("B_NSGA+RF", "A_NSGA2"), ("C_Claude", "B_NSGA+RF"), ("C_Claude", "A_NSGA2")]
    ps = np.array([wilcoxon(X[x], X[y]).pvalue for x, y in pares])
    aj = holm(ps)
    log(f"   {'':34}{'mediana da dif.':>16}{'vence':>8}{'p':>10}{'p (Holm)':>11}")
    comp = {}
    for (x, y), p, pa in zip(pares, ps, aj):
        comp[(x, y)] = (np.mean(X[x] < X[y]), pa)
        log(f"   {NOMES[x] + ' x ' + NOMES[y]:34}{np.median(X[x] - X[y]):16.4f}"
            f"{np.mean(X[x] < X[y]):8.0%}{p:10.1e}{pa:11.1e}")
    for ctl in ("C_Perturb", "C_Aleat"):
        if ctl in X:
            log(f"   {NOMES['C_Claude'] + ' x ' + NOMES[ctl]:34}{np.median(X['C_Claude'] - X[ctl]):16.4f}"
                f"{np.mean(X['C_Claude'] < X[ctl]):8.0%}{wilcoxon(X['C_Claude'], X[ctl]).pvalue:10.1e}")
    ma, mb, mc = (np.median(X[a]) for a in ("A_NSGA2", "B_NSGA+RF", "C_Claude"))
    log(f"   Queda da mediana: A -> B {ma - mb:.4f} ({(ma - mb) / ma:.0%}); B -> C {mb - mc:.4f} "
        f"({(mb - mc) / mb:.0%}); A -> C {ma - mc:.4f} ({(ma - mc) / ma:.0%})")

    log("\n3. Por grupo de funções (mediana das 15 instâncias; [melhor das três])")
    log(f"   {'função':>6}  {'grupo':<46}{'A':>7}{'B':>7}{'C':>7}   C vence B")
    por_grupo = {}
    melhor = {a: 0 for a in ("A_NSGA2", "B_NSGA+RF", "C_Claude")}
    funcoes = sorted({k[0] for k in chaves})
    for f in funcoes:
        idx = [i for i, k in enumerate(chaves) if k[0] == f]
        med = {a: np.median(X[a][idx]) for a in ("A_NSGA2", "B_NSGA+RF", "C_Claude")}
        por_grupo[f] = med
        top = min(med, key=med.get)
        melhor[top] += 1
        cel = {a: (f"[{med[a]:.3f}]" if a == top else f" {med[a]:.3f} ") for a in med}
        log(f"   {'f%02d' % f:>6}  {gr[f]:<46}{cel['A_NSGA2']:>8}{cel['B_NSGA+RF']:>8}"
            f"{cel['C_Claude']:>8}   {np.mean(X['C_Claude'][idx] < X['B_NSGA+RF'][idx]):5.0%}")
    log(f"   Melhor mediana: A em {melhor['A_NSGA2']}, B em {melhor['B_NSGA+RF']}, C em "
        f"{melhor['C_Claude']} das {len(funcoes)} funções")

    log("\n4. Mesma qualidade com menos avaliações? Primeira avaliação em que a variante atinge o")
    log("   delta_HV FINAL da outra, na mesma execução (% do orçamento; mediana entre as que atingem)")
    economia = {}
    for quem, alvo in (("B_NSGA+RF", "A_NSGA2"), ("C_Claude", "A_NSGA2"), ("C_Claude", "B_NSGA+RF")):
        fr = []
        for k in chaves:
            t = primeira_vez(T[quem][k], fin[alvo][k])
            fr.append(np.nan if t is None else t / orcamento(d))
        fr = np.array(fr)
        economia[(quem, alvo)] = fr
        ok = fr[~np.isnan(fr)]
        log(f"   {NOMES[quem]:<18} atinge o final de {NOMES[alvo]:<12}: em {np.mean(~np.isnan(fr)):4.0%} "
            f"das execuções; nelas, com {np.median(ok):4.0%} do orçamento "
            f"({np.median(ok) * orcamento(d):.0f} de {orcamento(d)} avaliações)")

    log("\n5. Custo por execução")
    ta = [t for (a, k), t in tempos_ab.items() if a == "A_NSGA2" and k in fin["A_NSGA2"] and k[1] == d]
    tb = [t for (a, k), t in tempos_ab.items() if a == "B_NSGA+RF" and k in fin["A_NSGA2"] and k[1] == d]
    exd = [l for l in ex_c if int(l["dimensao"]) == d]
    novas = [l for l in exd if int(l["do_cache"]) == 0]
    n_novas = sum(int(l["chamadas"]) - int(l["do_cache"]) for l in exd)
    t_llm = sum(float(l["tempo_llm_s"]) for l in exd)
    tc = f"{np.median([float(l['tempo_s']) for l in novas]):.0f} s" if novas else "— (só do cache)"
    log(f"   A: {np.median(ta):.3f} s | B: {np.median(tb):.2f} s | C: {tc} (quase tudo é a espera pelo Claude)")
    if exd:
        log(f"   C: {sum(int(l['chamadas']) for l in exd)} chamadas ao Claude "
            f"({sum(int(l['chamadas']) for l in exd) // len(exd)} por execução, 1 por geração), "
            + (f"{t_llm / n_novas:.1f} s por chamada, " if n_novas else "")
            + f"{sum(int(l['falhas']) for l in exd)} falhas")
    return dict(por_grupo=por_grupo, economia=economia, comp=comp, med=(ma, mb, mc),
                melhor=melhor, funcoes=funcoes)


def main():
    os.makedirs(PASTA, exist_ok=True)
    algs = [a for a in ORIGEM if os.path.isdir(os.path.join(ORIGEM[a], "exdata", a)) or a in PRINCIPAIS]
    pastas = {a: montar_subconjunto(a) for a in algs}
    fin = {a: {(r["funcao"], r["dimensao"], r["instancia"]): r["delta_hv"]
               for r in ler_resultados_finais(pastas[a])} for a in algs}
    # Dimensões em que TODAS as variantes principais têm as 15 x 15 execuções
    n_dim = len(FUNCOES) * len(INSTS)
    dims = [d for d in DIMS
            if all(sum(1 for k in fin[a] if k[1] == d) == n_dim for a in PRINCIPAIS)]
    faltam = [d for d in DIMS if d not in dims]
    if not dims:
        raise SystemExit("Nenhuma dimensão com todas as variantes completas.")
    algs = [a for a in algs if all(sum(1 for k in fin[a] if k[1] == d) == n_dim for d in dims)]
    chaves_todas = sorted(k for k in fin["A_NSGA2"] if k[1] in dims)
    with open(f"{PASTA}/final_finais.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["funcao", "dimensao", "instancia"] + algs)
        for k in chaves_todas:
            w.writerow(list(k) + [repr(float(fin[a][k])) for a in algs])

    log("=" * 80)
    log("FASE 6 — COMPARAÇÃO FINAL A x B x C")
    log(f"{len(FUNCOES)} funções (uma por grupo) x D = {', '.join(map(str, dims))} x {len(INSTS)} "
        f"instâncias = {n_dim} execuções por variante e dimensão, pareadas (mesma seed)")
    log(f"Orçamento {P['orcamento_por_dimensao']} x D; população {P['tam_pop']}; amostra inicial "
        f"{P['n_inicial']}; C: Claude {LLM['modelo']} ({LLM['esforco']}), {LLM['n_propostas']} "
        "propostas por geração")
    if faltam:
        log(f"AVISO: D = {', '.join(map(str, faltam))} ainda sem todas as variantes completas; fica de fora.")
    log("=" * 80)

    gr = grupo_da_funcao()
    T = {a: trajetorias(pastas[a]) for a in PRINCIPAIS}
    tempos_ab = {}
    with open(os.path.join(cp.PASTA_COMPARACAO, "resultados", "execucoes_ab.csv"), encoding="utf-8") as f:
        for l in csv.DictReader(f):
            tempos_ab[(l["algoritmo"], (int(l["funcao"]), int(l["dimensao"]), int(l["instancia"])))] = \
                float(l["tempo_s"])
    with open(os.path.join(cp.PASTA_LLM, "resultados", "execucoes_C_Claude.csv"), encoding="utf-8") as f:
        ex_c = list(csv.DictReader(f))

    R = {}
    for d in dims:
        chaves = [k for k in chaves_todas if k[1] == d]
        X = {a: np.array([fin[a][k] for k in chaves]) for a in algs}
        R[d] = secao_dimensao(d, chaves, X, fin, T, algs, tempos_ab, ex_c, gr)
        R[d]["chaves"] = chaves

    if len(dims) > 1:
        log("\n" + "=" * 80)
        log("RESUMO POR DIMENSÃO")
        log("=" * 80)
        log(f"   {'D':>3} {'A':>7} {'B':>7} {'C':>7}  {'C vence B':>9} {'p (Holm)':>9}  {'C vence A':>9}"
            f"  {'C atinge A':>10} {'com':>5}  {'C melhor em':>11}")
        for d in dims:
            r = R[d]
            ma, mb, mc = r["med"]
            fr = r["economia"][("C_Claude", "A_NSGA2")]
            vb, pb = r["comp"][("C_Claude", "B_NSGA+RF")]
            va, _ = r["comp"][("C_Claude", "A_NSGA2")]
            log(f"   {d:>3} {ma:7.3f} {mb:7.3f} {mc:7.3f}  {vb:9.0%} {pb:9.1e}  {va:9.0%}"
                f"  {np.mean(~np.isnan(fr)):10.0%} {np.nanmedian(fr):5.0%}  "
                f"{r['melhor']['C_Claude']:>4} de {len(r['funcoes'])}")
        todas = {a: np.array([fin[a][k] for k in chaves_todas]) for a in PRINCIPAIS}
        log(f"   Todas as dimensões ({len(chaves_todas)} execuções): C vence B em "
            f"{np.mean(todas['C_Claude'] < todas['B_NSGA+RF']):.0%} (p = "
            f"{wilcoxon(todas['C_Claude'], todas['B_NSGA+RF']).pvalue:.1e}) e A em "
            f"{np.mean(todas['C_Claude'] < todas['A_NSGA2']):.0%} (p = "
            f"{wilcoxon(todas['C_Claude'], todas['A_NSGA2']).pvalue:.1e})")

    with open(f"{PASTA}/final_resumo.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")

    # --- Gráficos ---------------------------------------------------------
    nd = len(dims)
    # F2: convergência, um painel por dimensão
    fig, axes = plt.subplots(1, nd, figsize=(5.2 * nd, 4.4), squeeze=False)
    for ax, d in zip(axes[0], dims):
        chaves = R[d]["chaves"]
        pontos = np.unique(np.linspace(d, orcamento(d), 80).astype(int))
        fim = {}
        for a in PRINCIPAIS:
            M = np.array([[valor_em(T[a][k], p) for p in pontos] for k in chaves])
            med = np.nanmedian(M, axis=0)
            if a != "Aleatoria":
                ax.fill_between(pontos, np.nanpercentile(M, 25, axis=0), np.nanpercentile(M, 75, axis=0),
                                color=CORES[a], alpha=0.10, lw=0)
            ax.plot(pontos, med, color=CORES[a], lw=2.2 if a == "C_Claude" else 1.8, label=NOMES[a])
            fim[a] = med[-1]
        ax.axvline(P["n_inicial"], color="#b0b0b0", lw=1, ls=":")
        ax.set_yscale("log")
        ax.set_yticks([0.1, 0.2, 0.3, 0.5, 1.0])
        ax.set_yticklabels(["0.1", "0.2", "0.3", "0.5", "1"])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlim(0, orcamento(d) * 1.16)
        ult = None
        for y, a in sorted(((fim[a], a) for a in PRINCIPAIS), reverse=True):
            yy = y if ult is None or ult / y > 1.07 else ult / 1.07
            ax.text(orcamento(d) * 1.01, yy, f"{y:.3f}", color=CORES[a], fontsize=9, va="center")
            ult = yy
        ax.set_xlabel("avaliações reais")
        ax.set_title(f"D = {d} (orçamento {orcamento(d)})", loc="left", fontsize=10)
    axes[0][0].set_ylabel("delta_HV do COCO (mediana; menor é melhor)")
    alcas, rotulos = axes[0][0].get_legend_handles_labels()
    fig.legend(alcas, rotulos, frameon=False, loc="lower center", ncol=len(rotulos), fontsize=9,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"F2 — Convergência: {len(FUNCOES)} funções x {len(INSTS)} instâncias "
                 "(faixa = quartis; linha pontilhada = fim da amostra inicial)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(f"{PASTA}/F2_convergencia.png", dpi=150)
    plt.close(fig)

    # F3: por grupo, um painel por dimensão (mesma ordem de funções)
    ordem = sorted(FUNCOES, key=lambda f: R[dims[0]]["por_grupo"][f]["A_NSGA2"])
    fig, axes = plt.subplots(1, nd, figsize=(3.4 * nd + 3.6, 6.6), sharey=True, squeeze=False)
    y = np.arange(len(ordem))[::-1]
    est = {"A_NSGA2": dict(s=95, facecolor="none", edgecolor=CORES["A_NSGA2"], linewidth=2),
           "B_NSGA+RF": dict(s=55, color=CORES["B_NSGA+RF"], edgecolor="white", linewidth=1),
           "C_Claude": dict(s=55, color=CORES["C_Claude"], marker="D", edgecolor="white", linewidth=1)}
    for ax, d in zip(axes[0], dims):
        pg = R[d]["por_grupo"]
        for yi, f in zip(y, ordem):
            ax.plot([min(pg[f].values()), max(pg[f].values())], [yi, yi], color="#d3d7de", lw=2, zorder=1)
        for a in ("A_NSGA2", "B_NSGA+RF", "C_Claude"):
            ax.scatter([pg[f][a] for f in ordem], y, zorder=3, label=NOMES[a], **est[a])
        ax.set_title(f"D = {d}", loc="left", fontsize=10)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("delta_HV final, mediana")
    axes[0][0].set_yticks(y)
    axes[0][0].set_yticklabels([f"f{f:02d}  {gr[f]}" for f in ordem], fontsize=9)
    axes[0][0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.04), ncol=3)
    fig.tight_layout()
    fig.savefig(f"{PASTA}/F3_grupos.png", dpi=150)
    plt.close(fig)

    # F4: economia, um painel por dimensão
    fig, axes = plt.subplots(1, nd, figsize=(5.0 * nd, 4.2), sharey=True, squeeze=False)
    xs = np.linspace(0, 1, 101)
    est = {("B_NSGA+RF", "A_NSGA2"): (CORES["B_NSGA+RF"], "-", "B atinge o final de A"),
           ("C_Claude", "A_NSGA2"): (CORES["C_Claude"], "-", "C atinge o final de A"),
           ("C_Claude", "B_NSGA+RF"): (CORES["C_Claude"], "--", "C atinge o final de B")}
    for ax, d in zip(axes[0], dims):
        for chave, (cor, ls, rot) in est.items():
            fr = R[d]["economia"][chave]
            ax.plot(100 * xs, [100 * np.mean(fr <= x) for x in xs], color=cor, ls=ls, lw=2, label=rot)
        ax.axvline(100, color="#8a8a8a", lw=1, ls=":")
        ax.set_xlim(0, 105)
        ax.set_ylim(0, 100)
        ax.set_xlabel("% do orçamento gasto")
        ax.set_title(f"D = {d}", loc="left", fontsize=10)
    axes[0][0].set_ylabel("% das execuções em que já atingiu\na qualidade final da outra variante")
    axes[0][0].legend(frameon=False, loc="upper left", fontsize=8)
    fig.suptitle("F4 — Mesma qualidade com menos avaliações", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{PASTA}/F4_economia.png", dpi=150)
    plt.close(fig)

    # F1: ECDF do COCO
    print("Gerando a análise do cocopp (1 a 3 min)...", flush=True)
    if os.path.exists("ppdata"):
        shutil.rmtree("ppdata")
    subprocess.run([sys.executable, "-m", "cocopp", "-o", "ppdata"] + [pastas[a] for a in PRINCIPAIS],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    import cairosvg
    for f_antigo in glob.glob(f"{PASTA}/F1_ecdf_*D.png"):
        os.remove(f_antigo)
    for dd in dims:
        achados = glob.glob(f"ppdata/**/pprldmany_{dd:02d}D_noiselessall.svg", recursive=True)
        if achados:
            cairosvg.svg2png(url=achados[0], write_to=f"{PASTA}/F1_ecdf_{dd:02d}D.png", output_width=900)
        else:
            print(f"  [aviso] o cocopp não gerou a ECDF de D = {dd}")
    print("Pronto. Tabelas em resultados/final_resumo.txt; análise do COCO em ppdata/index.html")


if __name__ == "__main__":
    main()
