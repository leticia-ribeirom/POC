"""
testes_llm.py — Testes de sanidade da variante C (todos grátis, com o LLM falso).

Rode com:   python testes_llm.py        (~1 min)

  L1  Gancho neutro: um gerador_extra que não propõe nada dá EXATAMENTE a variante B
      (e B sem gancho continua igual ao resultado da Fase 4).
  L2  Orçamento exato: com o LLM falso, cada execução usa exatamente 30 x D avaliações
      (as propostas do LLM não gastam avaliação sozinhas).
  L3  Leitura da resposta: JSON puro, JSON dentro de ```json```, texto antes, números
      fora de [-5, 5] (corrigidos), dimensão errada (descartada), resposta cortada e
      lixo (nenhum vetor, sem erro).
  L4  Cache e reprodutibilidade: um "LLM" que responde diferente a cada chamada; com o
      cache, a segunda execução não chama o LLM nenhuma vez e dá o mesmo resultado.
  L5  Uma chamada por geração, e resposta inválida não quebra a execução (vira B).
  L6  O gancho funciona: parte das propostas do LLM falso é escolhida pelo Random Forest
      e avaliada.
  L7  Chamada pelo Claude Code, com um comando 'claude' SIMULADO (nada é enviado):
      a ANTHROPIC_API_KEY é retirada do ambiente (para usar a assinatura, nunca
      cobrança por uso), nenhuma ferramenta é liberada, o limite de uso atingido
      faz o cliente esperar e repetir, e a resposta é lida.
  L8  Modo "só cache" (reproduzir a variante C sem chamar o Claude): com o cache completo,
      a execução é idêntica à original; com o cache incompleto, para com erro (nunca
      segue em silêncio sem o LLM).
"""

import csv
import json
import os
import shutil
import tempfile

import cocoex
import numpy as np

import caminho_projeto
from llm_operador import (CacheRespostas, ClienteFalso, OperadorLLM, ler_resposta,
                          montar_prompt)
from nsga2_surrogate import rodar_nsga2_surrogate, SurrogateRF
from problemas import obter_problema_bbob
from protocolo import PROTOCOLO_BBOB as P, SURROGATE, N_CANDIDATOS_FASE3, orcamento

resultados = []


def relatar(nome, ok, criterio):
    resultados.append(ok)
    print(f"[{'PASSOU' if ok else 'FALHOU'}] {nome}: {criterio}\n")


_suites = []   # mantém as suítes vivas enquanto os problemas são usados


def problema(f, d, inst):
    suite = cocoex.Suite("bbob-biobj", "", "")
    _suites.append(suite)
    return obter_problema_bbob(suite.get_problem_by_function_dimension_instance(f, d, inst))


def rodar(f, d, inst, gerador=None):
    prob = problema(f, d, inst)
    return rodar_nsga2_surrogate(
        prob, tam_pop=P["tam_pop"], n_candidatos=N_CANDIDATOS_FASE3, n_inicial=P["n_inicial"],
        orcamento=orcamento(d), seed=inst,
        surrogate=SurrogateRF(inst, n_arvores=SURROGATE["n_arvores"], alvo=SURROGATE["alvo"]),
        preselecao=SURROGATE["preselecao"], k_lcb=SURROGATE["k_lcb"], gerador_extra=gerador)


def mesma_execucao(r1, r2):
    return (r1["arquivo_X"].shape == r2["arquivo_X"].shape
            and np.array_equal(r1["arquivo_X"], r2["arquivo_X"])
            and np.array_equal(r1["arquivo_F"], r2["arquivo_F"]))


def teste_l1():
    print("L1 — Gancho neutro = variante B")
    casos = [(1, 5, 1), (24, 10, 2), (46, 10, 3)]
    iguais = all(mesma_execucao(rodar(*c), rodar(*c, gerador=lambda ctx: [])) for c in casos)
    # B sem gancho deve continuar igual ao que foi medido na Fase 4 (resultados/ab_finais.csv)
    ab = os.path.join(caminho_projeto.PASTA_COMPARACAO, "resultados", "ab_finais.csv")
    fase4 = "sem o arquivo da Fase 4"
    if os.path.exists(ab):
        from coco_utils import rodar_no_bbob, ler_resultados_finais
        with open(ab, encoding="utf-8") as fh:
            ref = {(int(l["funcao"]), int(l["dimensao"]), int(l["instancia"])): float(l["B_NSGA+RF"])
                   for l in csv.DictReader(fh)}

        def otim(problema, orc, seed):
            rodar_nsga2_surrogate(
                problema, tam_pop=P["tam_pop"], n_candidatos=N_CANDIDATOS_FASE3,
                n_inicial=P["n_inicial"], orcamento=orc, seed=seed,
                surrogate=SurrogateRF(seed, n_arvores=SURROGATE["n_arvores"], alvo=SURROGATE["alvo"]),
                preselecao=SURROGATE["preselecao"], k_lcb=SURROGATE["k_lcb"])
        pasta = rodar_no_bbob(otim, "teste_L1_B", [24], [10], [1, 2], orcamento,
                              lambda i: i, progresso=False)
        novos = ler_resultados_finais(pasta)
        shutil.rmtree(pasta, ignore_errors=True)
        dif = max(abs(n["delta_hv"] - ref[(n["funcao"], n["dimensao"], n["instancia"])]) for n in novos)
        iguais = iguais and dif < 1e-5   # o CSV da Fase 4 guarda 6 algarismos
        fase4 = f"diferença máxima para a Fase 4 = {dif:.1e}"
    print(f"3 execuções com gancho vazio idênticas a B; {fase4}")
    relatar("L1 gancho neutro", iguais,
            "critério: mesmas avaliações (x e f) que B, e B igual ao delta_HV da Fase 4 (até o arredondamento do CSV)")


def teste_l2():
    print("L2 — Orçamento exato com o LLM falso")
    ok = True
    for d in (5, 10, 20):
        r = rodar(5, d, 1, OperadorLLM(ClienteFalso(1, "aleatorio")))
        print(f"D = {d:2d}: {r['avaliacoes']} avaliações (orçamento {orcamento(d)})")
        ok = ok and r["avaliacoes"] == orcamento(d) == len(r["arquivo_F"])
    relatar("L2 orçamento", ok, "critério: avaliações = 30 x D, nem uma a mais")


def teste_l3():
    print("L3 — Leitura e validação da resposta")
    lim = ([-5.0] * 3, [5.0] * 3)
    casos = [
        ('[[1, 2, 3], [0.5, -0.5, 0]]', 2, 0, 0),                      # o formato pedido
        ('{"solucoes": [[1, 2, 3], [0.5, -0.5, 0]]}', 2, 0, 0),
        ('```json\n{"solucoes": [[1, 2, 3]]}\n```', 1, 0, 0),
        ('Aqui estão: {"solucoes": [[1, 2, 3]]} Boa sorte!', 1, 0, 0),
        ('{"solucoes": [[9, 2, 3], [1, 2, -7.5]]}', 2, 2, 0),
        ('{"solucoes": [[1, 2], [1, 2, 3, 4], [1, 2, 3]]}', 1, 0, 2),
        ('[[1, 2, 3], [4, 4, 4], [0.1, 0.', 2, 0, 0),                  # resposta cortada
        ('não sei', 0, 0, 0),
        ('{"outra_chave": 3}', 0, 0, 0),
    ]
    ok = True
    for texto, n_val, n_corr, n_inv in casos:
        v, e = ler_resposta(texto, 3, lim)
        certo = (e["validos"], e["corrigidos"], e["invalidos"]) == (n_val, n_corr, n_inv)
        certo = certo and all(np.all(np.abs(x) <= 5) for x in v)
        ok = ok and certo
        print(f"{'ok ' if certo else 'ERRO'} {texto[:45]!r:50} -> {e}")
    relatar("L3 leitura", ok, "critério: o número esperado de vetores válidos, corrigidos e "
                              "descartados em cada caso, e todos dentro de [-5, 5]")


class ClienteVariavel:
    """Responde algo diferente a cada chamada (como a API real) e conta as chamadas."""

    def __init__(self):
        self.nome = "teste:variavel"
        self.n = 0
        self.rng = np.random.default_rng()   # sem seed: não reproduzível de propósito

    def responder(self, prompt, contexto):
        self.n += 1
        X = self.rng.uniform(-5, 5, size=(contexto["n_propostas"], contexto["n_var"]))
        return json.dumps(X.tolist()), dict(parou_por="ok")


def teste_l4():
    print("L4 — Cache e reprodutibilidade")
    pasta = tempfile.mkdtemp()
    try:
        c1 = ClienteVariavel()
        r1 = rodar(7, 5, 1, OperadorLLM(c1, cache=CacheRespostas(pasta)))
        c2 = ClienteVariavel()
        r2 = rodar(7, 5, 1, OperadorLLM(c2, cache=CacheRespostas(pasta)))
        c3 = ClienteVariavel()
        r3 = rodar(7, 5, 1, OperadorLLM(c3))   # sem cache: outra execução
    finally:
        shutil.rmtree(pasta)
    print(f"1ª execução: {c1.n} chamadas | 2ª (com cache): {c2.n} chamadas | "
          f"idênticas: {mesma_execucao(r1, r2)} | sem cache, idêntica: {mesma_execucao(r1, r3)}")
    relatar("L4 cache", c1.n > 0 and c2.n == 0 and mesma_execucao(r1, r2) and not mesma_execucao(r1, r3),
            "critério: com o cache, zero chamadas novas e a mesma execução; sem o cache, outra")


def teste_l5():
    print("L5 — Uma chamada por geração; resposta inválida não quebra")
    op = OperadorLLM(ClienteFalso(1, "aleatorio"))
    r = rodar(20, 10, 1, op)
    geracoes = len(r["historico"]) - 1
    op_inv = OperadorLLM(ClienteFalso(1, "invalido"))
    r_inv = rodar(20, 10, 1, op_inv)
    r_b = rodar(20, 10, 1)
    print(f"gerações: {geracoes} | chamadas: {op.est['chamadas']} | inválido: "
          f"{op_inv.est['validos']} vetores válidos, execução igual a B: {mesma_execucao(r_inv, r_b)}")
    relatar("L5 chamadas e falhas", op.est["chamadas"] == geracoes and op_inv.est["validos"] == 0
            and mesma_execucao(r_inv, r_b),
            "critério: chamadas = gerações; com respostas inválidas, a execução é a da variante B")


def teste_l6():
    print("L6 — O Random Forest escolhe propostas do LLM")
    op = OperadorLLM(ClienteFalso(2, "perturba"))
    r = rodar(1, 10, 2, op)
    escolhidos = sum(h["n_extra_escolhidos"] for h in r["historico"])
    total = r["avaliacoes"] - P["n_inicial"]
    print(f"propostas avaliadas: {escolhidos} de {total} ({escolhidos / total:.0%})")
    relatar("L6 gancho funciona", 0 < escolhidos <= total,
            "critério: pelo menos uma proposta do LLM é escolhida e avaliada")


CLAUDE_SIMULADO = r'''"""Imita o comando 'claude' (sem chamar nada de verdade) para o teste L7."""
import json, os, sys
log = os.environ["LOG_TESTE_L7"]
args = sys.argv[1:]
if args[:2] == ["auth", "status"]:
    print(json.dumps({{"authMethod": "claude.ai"}}))
    sys.exit(0)
n = sum(1 for _ in open(log)) if os.path.exists(log) else 0
with open(log, "a") as f:
    f.write(json.dumps({{"args": args, "tem_chave": "ANTHROPIC_API_KEY" in os.environ}}) + "\n")
if n == 0:   # primeira chamada: finge que o limite de uso acabou
    print(json.dumps({{"is_error": True, "result": "Usage limit reached. Resets at 3am."}}))
    sys.exit(1)
d = int(sys.stdin.read().split(" tem ")[1].split()[0])
print(json.dumps({{"is_error": False, "subtype": "success",
                  "result": json.dumps([[0.5] * d] * 3), "modelUsage": {{"claude-haiku-teste": {{}}}}}}))
'''


def teste_l7():
    print("L7 — Chamada pelo Claude Code (com um 'claude' simulado, sem custo)")
    import sys
    from llm_operador import ClienteClaudeCode
    pasta = tempfile.mkdtemp()
    caminho_antigo, chave_antiga = os.environ.get("PATH", ""), os.environ.get("ANTHROPIC_API_KEY")
    try:
        script = os.path.join(pasta, "claude_simulado.py")
        with open(script, "w", encoding="utf-8") as f:
            f.write(CLAUDE_SIMULADO.format())
        if os.name == "nt":   # Windows: um claude.cmd que chama o script
            with open(os.path.join(pasta, "claude.cmd"), "w") as f:
                f.write(f'@"{sys.executable}" "{script}" %*\n')
        else:
            exe = os.path.join(pasta, "claude")
            with open(exe, "w") as f:
                f.write(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
            os.chmod(exe, 0o755)
        os.environ["PATH"] = pasta + os.pathsep + caminho_antigo
        os.environ["LOG_TESTE_L7"] = os.path.join(pasta, "log.jsonl")
        os.environ["ANTHROPIC_API_KEY"] = "chave-falsa-que-NAO-pode-chegar-ao-claude"
        cli = ClienteClaudeCode(espera_limite_min=0)
        prompt = montar_prompt(dict(pop_X=np.zeros((20, 4)), pop_F=np.random.rand(20, 2),
                                    limites=([-5] * 4, [5] * 4), n_var=4, geracao=1), 20, 20)
        texto, _ = cli.responder(prompt)
        vetores, _ = ler_resposta(texto, 4, ([-5] * 4, [5] * 4))
        chamadas = [json.loads(l) for l in open(os.environ["LOG_TESTE_L7"])]
    finally:
        os.environ["PATH"] = caminho_antigo
        if chave_antiga is None:
            os.environ.pop("ANTHROPIC_API_KEY", None)
        else:
            os.environ["ANTHROPIC_API_KEY"] = chave_antiga
        shutil.rmtree(pasta)
    args = chamadas[-1]["args"]
    sem_chave = not any(c["tem_chave"] for c in chamadas)
    sem_ferramentas = args[args.index("--tools") + 1] == ""
    print(f"chamadas: {len(chamadas)} (1 com limite atingido + 1 normal) | vetores lidos: "
          f"{len(vetores)} | ANTHROPIC_API_KEY chegou ao claude: {not sem_chave} | "
          f"sem ferramentas: {sem_ferramentas} | modelo: {cli.modelo_usado}")
    relatar("L7 Claude Code", len(chamadas) == 2 and len(vetores) == 3 and sem_chave and sem_ferramentas,
            "critério: espera o limite e repete; lê a resposta; a ANTHROPIC_API_KEY é retirada "
            "do ambiente; nenhuma ferramenta liberada")


def teste_l8():
    print("L8 — Reproduzir só com o cache")
    from llm_operador import ClienteSoCache, FaltaNoCache, nome_cliente_claude
    pasta = tempfile.mkdtemp()
    try:
        original = ClienteVariavel()
        original.nome = nome_cliente_claude()      # grava como se fosse o Claude
        r1 = rodar(9, 5, 2, OperadorLLM(original, cache=CacheRespostas(pasta)))
        r2 = rodar(9, 5, 2, OperadorLLM(ClienteSoCache(), cache=CacheRespostas(pasta)))
        identica = mesma_execucao(r1, r2)
        try:
            rodar(9, 5, 3, OperadorLLM(ClienteSoCache(), cache=CacheRespostas(pasta)))
            parou = False
        except FaltaNoCache:
            parou = True
    finally:
        shutil.rmtree(pasta)
    print(f"cache completo: execução idêntica = {identica} | cache sem a instância 3: parou com erro = {parou}")
    relatar("L8 só cache", identica and parou,
            "critério: com o cache, a mesma execução sem chamar nada; sem a resposta, erro claro")


if __name__ == "__main__":
    print(f"Prompt de exemplo tem {len(montar_prompt(dict(pop_X=np.zeros((20, 10)), pop_F=np.zeros((20, 2)), limites=([-5]*10, [5]*10), n_var=10, geracao=1), 20, 20))} caracteres (D = 10)\n")
    for t in (teste_l1, teste_l2, teste_l3, teste_l4, teste_l5, teste_l6, teste_l7, teste_l8):
        t()
    print(f"RESUMO: {sum(resultados)}/{len(resultados)} testes da variante C passaram.")
    if not all(resultados):
        raise SystemExit(1)
