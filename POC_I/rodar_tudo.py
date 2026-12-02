"""
rodar_tudo.py — Roda o projeto inteiro, na ordem certa.

Rode de dentro da pasta POC_I:

    python rodar_tudo.py            REPRODUZ o projeto inteiro (~5 h): benchmark, baseline,
                                    surrogate, A x B, controles da variante C e a variante C
                                    com o Claude A PARTIR DO CACHE (5. llm/cache_llm/): sem
                                    chamar o Claude, sem login, sem gastar limite de uso
    python rodar_tudo.py --claude   igual, mas a variante C CHAMA o Claude para o que não
                                    estiver no cache (e roda o piloto); várias horas, usa o
                                    limite de uso da sua assinatura
    python rodar_tudo.py --rapido   só os testes e as demonstrações (~2 min; nunca chama o Claude)
    python rodar_tudo.py --fase 5   só as etapas de uma pasta (1 = baseline, 2 = benchmark,
                                    3 = surrogate, 4 = comparação A x B, 5 = LLM);
                                    combine com --claude para incluir o Claude:
                                    python rodar_tudo.py --fase 5 --claude
    python rodar_tudo.py --lista    mostra as etapas sem rodar nada

O Claude (Fase 5) é chamado pelo Claude Code com o login da SUA ASSINATURA
(Pro/Max): sem chave de API e sem cobrança por uso. Por isso este script
RETIRA a variável ANTHROPIC_API_KEY (e as outras que trocariam a forma de
cobrança) do ambiente antes de rodar qualquer etapa. Antes das etapas com o
Claude, ele confere se o Claude Code está instalado e logado com a assinatura.
Deixe os "créditos de uso" (usage credits) desligados na sua conta do Claude.

Variante C com o Claude:
  - sem --claude: se houver respostas em 5. llm/cache_llm/, a variante C é refeita
    SÓ com elas (resultado idêntico ao original; para com erro se faltar alguma);
    se não houver cache, a etapa é pulada com aviso.
  - com --claude: o Claude Code é chamado para o que faltar no cache.

Funciona no Windows, no Mac e no Linux: cada script é chamado com o mesmo Python
que está rodando este arquivo (o do .venv, se ele estiver ativo) e de dentro da
própria pasta, para os resultados irem para o lugar certo. Se uma etapa falhar,
o script para e mostra qual foi.
"""

import json
import os
import shutil
import subprocess
import sys
import time

RAIZ = os.path.dirname(os.path.abspath(__file__))


def achar_pasta(arquivo_marca):
    """Acha a pasta (dentro de POC_I) que contém `arquivo_marca`, qualquer que seja o nome."""
    for nome in sorted(os.listdir(RAIZ)):
        pasta = os.path.join(RAIZ, nome)
        if os.path.isfile(os.path.join(pasta, arquivo_marca)):
            return pasta
    sys.exit(f"Não achei a pasta que contém {arquivo_marca} dentro de {RAIZ}.")


BENCHMARK = achar_pasta("testes_benchmark.py")
BASELINE = achar_pasta("testes_baseline.py")
SURROGATE = achar_pasta("testes_surrogate.py")
COMPARACAO = achar_pasta("experimento_ab.py")
LLM = achar_pasta("testes_llm.py")

# Variáveis que fariam o Claude Code cobrar por uso em vez de usar a assinatura.
VARIAVEIS_RETIRADAS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL",
                       "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX",
                       "CLAUDE_CODE_USE_FOUNDRY")

# (pasta, script e argumentos, descrição, entra no modo --rapido?, usa o Claude?)
ETAPAS = [
    (BENCHMARK, "funcoes_bbob.py", "Benchmark: lista das 55 funções", True, False),
    (BENCHMARK, "testes_benchmark.py", "Benchmark: testes B1 a B4", True, False),
    (BASELINE, "nsga2_baseline.py", "Baseline: demonstração (f1, D = 10)", True, False),
    (BASELINE, "testes_baseline.py", "Baseline: testes de correção T1 a T6", True, False),
    (BASELINE, "experimento_baseline.py", "Baseline: 2.475 execuções + análise do COCO", False, False),
    (BASELINE, "grafico_grupos.py", "Gráfico G1 (resultado por grupo de funções)", False, False),
    (BASELINE, "experimento_populacao.py", "Decisão: tamanho da população", False, False),
    (BASELINE, "grafico_populacao.py", "Gráfico P1 (população)", False, False),
    (BASELINE, "experimento_amostra_inicial.py", "Decisão: amostra inicial", False, False),
    (BASELINE, "grafico_amostra_inicial.py", "Gráfico A1 (amostra inicial)", False, False),
    (SURROGATE, "nsga2_surrogate.py", "Surrogate: demonstração da variante B", True, False),
    (SURROGATE, "testes_surrogate.py", "Surrogate: testes S1 a S5", True, False),
    (SURROGATE, "experimento_preselecao.py", "Decisão: regra de pré-seleção", False, False),
    (SURROGATE, "experimento_candidatos.py", "Decisão: candidatos por geração (~1 h)", False, False),
    (SURROGATE, "experimento_amostra_inicial_b.py", "Decisão: amostra inicial na variante B", False, False),
    (SURROGATE, "experimento_alvos.py", "Confirmação: alvos do Random Forest (~50 min)", False, False),
    (SURROGATE, "grafico_fase3.py", "Gráficos C1 e C2", False, False),
    (COMPARACAO, "experimento_ab.py", "Comparação A x B: 2.475 execuções (~1 h)", False, False),
    (COMPARACAO, "analise_ab.py", "Comparação A x B: tabelas, gráficos e ECDF", False, False),
    (LLM, "llm_operador.py", "LLM: demonstração com o LLM falso (grátis)", True, False),
    (LLM, "testes_llm.py", "LLM: testes L1 a L8 (grátis)", True, False),
    (LLM, "experimento_c.py --llm falso-aleatorio", "Controle: variante C com LLM falso (aleatório)", False, False),
    (LLM, "experimento_c.py --llm falso-perturba", "Controle: variante C com LLM falso (perturba)", False, False),
    (LLM, "piloto_claude.py", "Piloto com o Claude: 3 execuções, 39 chamadas", False, True),
    (LLM, "experimento_c.py --llm claude", "Variante C com o Claude: 675 execuções", False, "cache"),
    (LLM, "analise_c.py", "Variante C: tabelas e gráficos L1 e L2", False, False),
]


def assinatura_ok():
    """Confere se o Claude Code está instalado e logado com a assinatura."""
    claude = shutil.which("claude")
    if claude is None:
        return False, "o comando 'claude' (Claude Code) não foi encontrado"
    try:
        r = subprocess.run([claude, "auth", "status"], capture_output=True, text=True, timeout=60)
        metodo = json.loads(r.stdout).get("authMethod")
    except (subprocess.SubprocessError, ValueError, OSError) as e:
        return False, f"não consegui ler 'claude auth status' ({e})"
    if metodo != "claude.ai":
        return False, f"o Claude Code está com login '{metodo}', não com a assinatura (rode 'claude auth login')"
    return True, "Claude Code logado com a assinatura"


def main():
    rapido = "--rapido" in sys.argv
    com_claude = "--claude" in sys.argv and not rapido
    etapas = [e for e in ETAPAS if e[3] or not rapido]
    if "--fase" in sys.argv:
        pasta = {"1": BASELINE, "2": BENCHMARK, "3": SURROGATE, "4": COMPARACAO,
                 "5": LLM}[sys.argv[sys.argv.index("--fase") + 1]]
        etapas = [e for e in etapas if e[0] == pasta]
    # etapa "cache" (variante C com o Claude): com --claude, chama o Claude para o que
    # faltar; sem --claude, refaz só com o cache (ou é pulada, se não houver cache)
    tem_cache = any(n.endswith(".jsonl") for n in os.listdir(os.path.join(LLM, "cache_llm"))) \
        if os.path.isdir(os.path.join(LLM, "cache_llm")) else False
    ajustadas = []
    for pasta, script, desc, rap, claude in etapas:
        if claude == "cache" and not com_claude:
            if not tem_cache:
                print("Aviso: 5. llm/cache_llm/ está vazio; a variante C com o Claude será pulada "
                      "(copie o cache_llm/ do computador onde ela rodou, ou use --claude).")
                continue
            script, desc, claude = script + " --so-cache", desc + " (só do cache, sem chamar o Claude)", False
        elif claude == "cache":
            claude = True
        ajustadas.append((pasta, script, desc, rap, claude))
    etapas = ajustadas
    puladas = [e for e in etapas if e[4] and not com_claude]
    etapas = [e for e in etapas if not e[4] or com_claude]

    if "--lista" in sys.argv:
        for i, (pasta, script, desc, _, claude) in enumerate(etapas, 1):
            print(f"{i}. {desc}  ({os.path.basename(pasta)}/{script})")
        for pasta, script, desc, _, _ in puladas:
            print(f"-  {desc}  ({os.path.basename(pasta)}/{script})  [só com --claude]")
        return

    # Nunca deixar o Claude Code cobrar por uso: retira as variáveis do ambiente
    # (vale para este script e para todas as etapas que ele chama).
    retiradas = [v for v in VARIAVEIS_RETIRADAS if os.environ.pop(v, None) is not None]
    if retiradas:
        print(f"Aviso: retirei do ambiente {', '.join(retiradas)} (o Claude usa só a assinatura).")
    if any(e[4] for e in etapas):
        ok, msg = assinatura_ok()
        if not ok:
            sys.exit(f"As etapas com o Claude precisam do Claude Code com a assinatura: {msg}.")
        print(msg)

    print(f"Python: {sys.executable}")
    print(f"{len(etapas)} etapas{' (modo rápido)' if rapido else ''}")
    if puladas:
        print(f"{len(puladas)} etapas com o Claude ficam de fora (para incluí-las: --claude)")
    print()
    inicio = time.perf_counter()
    for i, (pasta, script, desc, _, _) in enumerate(etapas, 1):
        print("=" * 70)
        print(f"[{i}/{len(etapas)}] {desc}")
        print(f"      {os.path.basename(pasta)}/{script}")
        print("=" * 70, flush=True)
        t0 = time.perf_counter()
        r = subprocess.run([sys.executable] + script.split(), cwd=pasta)
        if r.returncode != 0:
            sys.exit(f"\nA etapa {i} ({os.path.basename(pasta)}/{script}) falhou. "
                     "Corrija o erro acima e rode de novo.")
        print(f"\n      ok em {time.perf_counter() - t0:.0f} s\n", flush=True)

    total = time.perf_counter() - inicio
    print("=" * 70)
    print(f"Tudo pronto em {total / 60:.1f} min.")
    print("Resultados: na pasta resultados/ de cada etapa")
    if not rapido:
        print(f"Análise do COCO: abra {os.path.basename(BASELINE)}/ppdata/index.html no navegador")


if __name__ == "__main__":
    main()
