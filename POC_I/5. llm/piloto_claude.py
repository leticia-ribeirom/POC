"""
piloto_claude.py — Fase 5: piloto com o Claude de verdade, ANTES do experimento.

Rode com:   python piloto_claude.py        (~5 a 10 min; 39 chamadas ao Claude)

Roda 3 execuções da variante C (f1, f24 e f46; D = 10; instância 1) com o Claude
pelo Claude Code, com a sua assinatura (sem chave de API e sem cobrança por uso).
Serve para responder, antes de gastar horas:
  - o Claude responde no formato pedido? (% de propostas válidas)
  - quanto tempo leva cada chamada? -> estimativa do tempo do experimento
  - quanto do seu limite de uso as chamadas consomem? Veja ANTES e DEPOIS de
    rodar a porcentagem usada em claude.ai > Configurações > Uso (Settings >
    Usage); a diferença corresponde a estas 39 chamadas. O script estima,
    a partir dela, quantas janelas de 5 horas o experimento vai ocupar.
  - o Random Forest escolhe as propostas do Claude?

As respostas vão para cache_llm/ e são REAPROVEITADAS pelo experimento_c.py
(as mesmas execuções fazem parte dele), então o piloto não é trabalho perdido.

Saída: resultados/piloto_claude.txt (e o prompt e a resposta da 1ª chamada).
"""

import csv
import os
import shutil
import sys
import time

import caminho_projeto
from coco_utils import rodar_no_bbob, ler_resultados_finais
from llm_operador import ClienteClaudeCode, conferir_assinatura, criar_operador
from nsga2_surrogate import rodar_nsga2_surrogate, SurrogateRF
from protocolo import (PROTOCOLO_BBOB as P, SURROGATE, N_CANDIDATOS_FASE3, LLM,
                       FUNCOES_SUBCONJUNTO, DIMENSOES_SUBCONJUNTO, orcamento, seed_da_instancia)

FUNCOES_PILOTO = [1, 24, 46]
linhas = []


def log(msg=""):
    print(msg, flush=True)
    linhas.append(msg)


def main():
    ok, msg = conferir_assinatura()
    print(msg)
    if not ok:
        sys.exit(1)
    cliente = ClienteClaudeCode()
    print("Antes de continuar, anote a % de uso em claude.ai > Configurações > Uso.")
    res = []

    def otimizador(problema, orc, seed):
        op = criar_operador("claude", seed, arquivo_cache="piloto.jsonl", cliente_claude=cliente)
        r = rodar_nsga2_surrogate(
            problema, tam_pop=P["tam_pop"], n_candidatos=N_CANDIDATOS_FASE3,
            n_inicial=P["n_inicial"], orcamento=orc, seed=seed,
            surrogate=SurrogateRF(seed, n_arvores=SURROGATE["n_arvores"], alvo=SURROGATE["alvo"]),
            preselecao=SURROGATE["preselecao"], k_lcb=SURROGATE["k_lcb"], gerador_extra=op)
        res.append((problema["coco"].id_function, op, r))
        print(f"  f{problema['coco'].id_function:02d}: {op.est['chamadas']} chamadas, "
              f"{op.est['validos']} propostas válidas, {r['tempo_s']:.0f} s", flush=True)

    t0 = time.perf_counter()
    pasta = rodar_no_bbob(otimizador, "piloto_C", FUNCOES_PILOTO, [10], [1], orcamento,
                          seed_da_instancia, progresso=False)
    total_s = time.perf_counter() - t0
    finais = {l["funcao"]: l["delta_hv"] for l in ler_resultados_finais(pasta)}
    shutil.rmtree(pasta, ignore_errors=True)

    ab = {}
    arq = os.path.join(caminho_projeto.PASTA_COMPARACAO, "resultados", "ab_finais.csv")
    if os.path.exists(arq):
        with open(arq, encoding="utf-8") as f:
            for l in csv.DictReader(f):
                if l["dimensao"] == "10" and l["instancia"] == "1":
                    ab[int(l["funcao"])] = (float(l["A_NSGA2"]), float(l["B_NSGA+RF"]))

    cham = sum(op.est["chamadas"] for _, op, _ in res)
    novas = sum(op.est["chamadas"] - op.est["do_cache"] for _, op, _ in res)
    tempo_llm = sum(op.est["tempo_llm_s"] for _, op, _ in res)
    pedidos = cham * LLM["n_propostas"]
    validos = sum(op.est["validos"] for _, op, _ in res)
    avaliadas = sum(sum(h["n_extra_escolhidos"] for h in r["historico"]) for _, _, r in res)
    total_aval = sum(r["avaliacoes"] - P["n_inicial"] for _, _, r in res)

    log(f"PILOTO DA VARIANTE C — Claude Code ({cliente.nome}; modelo usado: {cliente.modelo_usado})")
    log(f"Opções retiradas por incompatibilidade com esta versão do Claude Code: "
        f"{sorted(cliente.retiradas) or 'nenhuma'}")
    log(f"Chamadas: {cham} ({novas} novas, {cham - novas} do cache) | falhas: "
        f"{sum(op.est['falhas'] for _, op, _ in res)}")
    log(f"Propostas válidas: {validos} de {pedidos} pedidas ({validos / max(pedidos, 1):.0%}); "
        f"corrigidas (fora de [-5, 5]): {sum(op.est['corrigidos'] for _, op, _ in res)}; "
        f"descartadas: {sum(op.est['invalidos'] for _, op, _ in res)}")
    log(f"Propostas do Claude escolhidas pelo RF e avaliadas: {avaliadas} de {total_aval} "
        f"avaliações ({avaliadas / max(total_aval, 1):.0%})")
    if novas:
        por_chamada = tempo_llm / novas
        log(f"Tempo por chamada: {por_chamada:.1f} s | tempo total do piloto: {total_s / 60:.1f} min")
        n_sub = (len(FUNCOES_SUBCONJUNTO) * len(DIMENSOES_SUBCONJUNTO) * len(P["instancias"])
                 * 13)   # D = 10: (300 - 40) / 20 = 13 gerações por execução
        log(f"Estimativa do experimento no subconjunto: ~{n_sub} chamadas, "
            f"~{n_sub * por_chamada / 3600 / LLM['processos']:.1f} h com {LLM['processos']} processos "
            "(sem contar esperas pelo limite de uso)")
        log(f"Limite de uso: se estas {novas} chamadas consumiram p% da janela de 5 h, o "
            f"subconjunto consome ~{n_sub / novas:.0f} x p% (ex.: p = 2 -> ~{2 * n_sub / novas:.0f}% "
            f"-> {2 * n_sub / novas / 100:.1f} janelas de 5 h). Confira também o limite semanal.")
    log("\ndelta_HV final (D = 10, instância 1; menor = melhor):")
    log(f"{'função':>7} {'A':>8} {'B':>8} {'C':>8}")
    for f in FUNCOES_PILOTO:
        a, b = ab.get(f, (float("nan"), float("nan")))
        log(f"{'f%02d' % f:>7} {a:8.3f} {b:8.3f} {finais.get(f, float('nan')):8.3f}")
    log("(3 execuções não permitem conclusão: o piloto só verifica o funcionamento e o custo.)")

    os.makedirs("resultados", exist_ok=True)
    with open("resultados/piloto_claude.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n\n" + "=" * 70 + "\nPrompt da 1ª chamada:\n"
                + res[0][1].primeiro_prompt + "\n")
    print("\nSalvo em resultados/piloto_claude.txt")


if __name__ == "__main__":
    main()
