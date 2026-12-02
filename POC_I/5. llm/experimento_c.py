"""
experimento_c.py — Fase 5: roda a variante C (NSGA-II + Random Forest + LLM).

Rode com:
  python experimento_c.py --llm falso-aleatorio    controle grátis: o "LLM" sorteia vetores (~5 min)
  python experimento_c.py --llm falso-perturba     controle grátis: o "LLM" copia as melhores com ruído
  python experimento_c.py --llm claude             o Claude, pelo Claude Code com a sua assinatura
  python experimento_c.py --llm claude --so-cache  REPRODUZ a variante C só com as respostas guardadas
                                                   em cache_llm/ (não chama o Claude, não precisa de
                                                   login, não gasta limite; ~5 min)
Opções:
  --escopo subconjunto | completo   15 funções (uma por grupo) x D = 5, 10 e 20 (padrão) ou as 55 funções
  --dimensoes 5 [10 20]             só essas dimensões (padrão: as do protocolo). Atenção: a pasta
                                    exdata/<nome> e os CSVs ficam só com as dimensões rodadas; o
                                    cache guarda tudo, então rodar depois com todas as dimensões
                                    refaz as já respondidas sem chamar o Claude de novo
  --processos N                     execuções em paralelo (padrão: 2 para o Claude, 4 para os falsos)
Depois:  python analise_c.py

Por que dois controles falsos? A variante C tem 120 candidatos por geração (100
do cruzamento e da mutação + 20 do LLM); a B tem 100. Se C ganhar de B, pode ser
só por ter MAIS candidatos. Os controles têm os mesmos 120 candidatos, mas sem
"inteligência": se o Claude não ganhar deles, o ganho não é do LLM.

Com o Claude:
  - não há chave de API nem cobrança por uso: as chamadas contam no limite de
    uso da sua assinatura (o mesmo do chat). Quando o limite acaba, o script
    espera e continua sozinho. Deixe os "créditos de uso" desligados na conta.
  - cada resposta vai para cache_llm/. Se o script parar no meio (queda de
    internet, computador desligado), rode o MESMO comando de novo: o que já
    foi respondido sai do cache, sem chamar o Claude outra vez.

Mesmo protocolo da Fase 4: orçamento 30 x D, amostra inicial 40, seed = número
da instância (a mesma de A e B), B com LCB e 100 candidatos.

Saídas:
  exdata/<nome>                     dados do COCO (C_Claude, C_Aleat ou C_Perturb)
  resultados/execucoes_<nome>.csv   por execução: tempo, chamadas, respostas válidas,
                                    propostas do LLM avaliadas
  resultados/finais_<nome>.csv      delta_HV final de cada execução (lido pela análise)
"""

import argparse
import csv
import os
import shutil
import time
from multiprocessing import Pool

import caminho_projeto  # noqa: F401
from coco_utils import rodar_no_bbob, ler_resultados_finais
from llm_operador import ClienteClaudeCode, conferir_assinatura, criar_operador
from nsga2_surrogate import rodar_nsga2_surrogate, SurrogateRF
from protocolo import (PROTOCOLO_BBOB as P, SURROGATE, N_CANDIDATOS_FASE3, LLM,
                       FUNCOES_SUBCONJUNTO, DIMENSOES_SUBCONJUNTO, orcamento, seed_da_instancia)

NOMES = {"claude": "C_Claude", "falso-aleatorio": "C_Aleat", "falso-perturba": "C_Perturb"}
COLUNAS = ["algoritmo", "funcao", "dimensao", "instancia", "tempo_s", "tempo_llm_s", "chamadas",
           "do_cache", "falhas", "lidos", "validos", "invalidos", "corrigidos",
           "propostas_avaliadas", "avaliacoes_apos_inicial"]


def rodar_parte(args):
    """Uma parte do experimento (algumas funções), num processo."""
    tipo, nome, parte, funcoes, dims, so_cache = args
    cliente = ClienteClaudeCode() if tipo == "claude" and not so_cache else None
    linhas = []

    def otimizador(problema, orc, seed):
        op = criar_operador(tipo, seed, arquivo_cache=f"{parte}.jsonl", cliente_claude=cliente,
                            so_cache=so_cache)
        r = rodar_nsga2_surrogate(
            problema, tam_pop=P["tam_pop"], n_candidatos=N_CANDIDATOS_FASE3,
            n_inicial=P["n_inicial"], orcamento=orc, seed=seed,
            surrogate=SurrogateRF(seed, n_arvores=SURROGATE["n_arvores"], alvo=SURROGATE["alvo"]),
            preselecao=SURROGATE["preselecao"], k_lcb=SURROGATE["k_lcb"], gerador_extra=op)
        c = problema["coco"]
        e = op.est
        linhas.append([nome, c.id_function, c.dimension, c.id_instance, round(r["tempo_s"], 2),
                       round(e["tempo_llm_s"], 2), e["chamadas"], e["do_cache"], e["falhas"],
                       e["lidos"], e["validos"], e["invalidos"], e["corrigidos"],
                       sum(h["n_extra_escolhidos"] for h in r["historico"]),
                       r["avaliacoes"] - P["n_inicial"]])
        if tipo == "claude" and not so_cache:
            print(f"  {nome} f{c.id_function:02d} D{c.dimension} i{c.id_instance:02d}: "
                  f"{e['chamadas']} chamadas ({e['do_cache']} do cache), {e['validos']} propostas "
                  f"válidas, {linhas[-1][13]} avaliadas | {r['tempo_s']:.0f} s", flush=True)

    rodar_no_bbob(otimizador, parte, funcoes, dims, P["instancias"], orcamento,
                  seed_da_instancia, progresso=False)
    return linhas


def juntar_partes(nome, partes):
    """Junta exdata/<parte> em exdata/<nome> (como na Fase 4: cada parte tem
    funções diferentes; só os .info são renomeados e o nome do algoritmo é corrigido)."""
    destino = os.path.join("exdata", nome)
    if os.path.exists(destino):
        shutil.rmtree(destino)
    os.makedirs(destino)
    for parte in partes:
        origem = os.path.join("exdata", parte)
        for raiz, _, arquivos in os.walk(origem):
            rel = os.path.relpath(raiz, origem)
            os.makedirs(os.path.join(destino, rel), exist_ok=True)
            for a in arquivos:
                novo = a.replace(".info", f"_{parte}.info") if a.endswith(".info") else a
                alvo = os.path.join(destino, rel, novo)
                if os.path.exists(alvo):
                    raise RuntimeError(f"Arquivo repetido ao juntar as partes: {alvo}")
                texto = open(os.path.join(raiz, a), encoding="utf-8").read()
                if a.endswith(".info"):
                    texto = texto.replace(f"algorithm = '{parte}'", f"algorithm = '{nome}'")
                open(alvo, "w", encoding="utf-8").write(texto)
        shutil.rmtree(origem)


def main():
    ap = argparse.ArgumentParser(description="Fase 5: variante C")
    ap.add_argument("--llm", choices=list(NOMES), required=True)
    ap.add_argument("--escopo", choices=["subconjunto", "completo"], default="subconjunto")
    ap.add_argument("--processos", type=int, default=None)
    ap.add_argument("--dimensoes", type=int, nargs="+", default=None,
                    help="só estas dimensões (ex.: --dimensoes 5); padrão: as do protocolo")
    ap.add_argument("--so-cache", action="store_true",
                    help="com --llm claude: só respostas do cache_llm/, sem chamar o Claude")
    a = ap.parse_args()
    if a.so_cache and a.llm != "claude":
        ap.error("--so-cache só vale com --llm claude")

    if a.so_cache:
        import glob
        if not glob.glob(os.path.join("cache_llm", "*.jsonl")):
            raise SystemExit("Não há respostas em cache_llm/. Copie para esta pasta o cache_llm/ do "
                             "computador onde a variante C rodou com o Claude.")
        print("Modo só cache: reproduzindo a variante C com as respostas guardadas (o Claude não "
              "é chamado).")
    elif a.llm == "claude":
        ok, msg = conferir_assinatura()
        print(msg)
        if not ok:
            raise SystemExit(1)
    nome = NOMES[a.llm]
    if a.escopo == "subconjunto":
        funcoes, dims = FUNCOES_SUBCONJUNTO, DIMENSOES_SUBCONJUNTO
    else:
        funcoes, dims = P["funcoes"], P["dimensoes"]
    if a.dimensoes:
        dims = sorted(set(a.dimensoes))
    n_proc = a.processos or (LLM["processos"] if a.llm == "claude" and not a.so_cache else 4)
    n_proc = max(1, min(n_proc, len(funcoes)))
    # divide as funções entre os processos (intercaladas, para equilibrar o tempo)
    grupos = [funcoes[k::n_proc] for k in range(n_proc)]
    trabalhos = [(a.llm, nome, f"{nome}_parte{k + 1}", g, dims, a.so_cache)
                 for k, g in enumerate(grupos)]
    n_exec = len(funcoes) * len(dims) * len(P["instancias"])
    geracoes = lambda d: -(-(orcamento(d) - P["n_inicial"]) // P["tam_pop"])
    n_cham = sum(len(funcoes) * len(P["instancias"]) * geracoes(d) for d in dims)
    print(f"Variante C com LLM '{a.llm}' -> exdata/{nome} | {len(funcoes)} funções x D = {dims} x "
          f"{len(P['instancias'])} instâncias = {n_exec} execuções | {n_proc} processos | "
          f"{LLM['n_propostas']} propostas por geração + {N_CANDIDATOS_FASE3} candidatos | "
          f"{n_cham} chamadas ao LLM (as que já estiverem no cache não chamam de novo)", flush=True)

    os.makedirs("resultados", exist_ok=True)
    t0 = time.perf_counter()
    with Pool(n_proc) as pool:
        linhas = [l for parte in pool.map(rodar_parte, trabalhos) for l in parte]
    juntar_partes(nome, [t[2] for t in trabalhos])
    # Os CSVs são ATUALIZADOS (não apagados): as execuções rodadas agora substituem as
    # mesmas execuções antigas, e as outras (ex.: outra dimensão) ficam. Assim, rodar só
    # --dimensoes 5 não apaga o resultado de D = 10.
    # No modo só cache, as estatísticas vão para um arquivo à parte (_reproducao); fora
    # dele, uma execução que veio inteira do cache mantém a linha antiga, que tem os
    # tempos reais das chamadas ao Claude.
    sufixo = "_reproducao" if a.so_cache else ""
    chave = lambda l: (int(l[1]), int(l[2]), int(l[3]))
    arq = f"resultados/execucoes_{nome}{sufixo}.csv"
    antigas = {}
    if os.path.exists(arq):
        with open(arq, encoding="utf-8") as f:
            for l in list(csv.reader(f))[1:]:
                antigas[chave(l)] = l
    for l in linhas:
        k = chave(l)
        if not a.so_cache and k in antigas and l[7] == l[6]:
            continue          # tudo do cache: a linha antiga tem os tempos reais
        antigas[k] = l
    with open(arq, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUNAS)
        w.writerows(antigas[k] for k in sorted(antigas))
    # delta_HV final de cada execução num CSV pequeno, que vai no zip e no git
    # (a pasta exdata/ não vai), para a análise funcionar em qualquer computador
    arq = f"resultados/finais_{nome}.csv"
    finais = {}
    if os.path.exists(arq):
        with open(arq, encoding="utf-8") as f:
            for l in csv.DictReader(f):
                finais[(int(l["funcao"]), int(l["dimensao"]), int(l["instancia"]))] = l["delta_hv"]
    for l in ler_resultados_finais(os.path.join("exdata", nome)):
        finais[(l["funcao"], l["dimensao"], l["instancia"])] = repr(l["delta_hv"])
    with open(arq, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["funcao", "dimensao", "instancia", "delta_hv"])
        w.writerows(list(k) + [finais[k]] for k in sorted(finais))
    cham = sum(l[6] for l in linhas)
    val = sum(l[10] for l in linhas)
    aval = sum(l[13] for l in linhas)
    tot = sum(l[14] for l in linhas)
    print(f"Pronto em {(time.perf_counter() - t0) / 60:.1f} min | {cham} chamadas "
          f"({sum(l[7] for l in linhas)} do cache, {sum(l[8] for l in linhas)} falhas) | "
          f"propostas válidas: {val} | avaliadas: {aval} de {tot} avaliações ({aval / max(tot, 1):.0%})")
    print("Agora rode: python analise_c.py")


if __name__ == "__main__":
    main()
