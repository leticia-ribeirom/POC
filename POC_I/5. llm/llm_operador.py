"""
llm_operador.py — Variante C: o LLM como gerador de candidatos.

"O LLM propõe, o surrogate julga." A cada geração da variante B:

  1. o operador monta um PROMPT curto com a população atual (as 20 soluções
     sobreviventes, avaliadas de verdade);
  2. pede ao Claude n_propostas vetores x novos;
  3. LÊ e VALIDA a resposta (dimensão certa, números finitos, dentro de [-5, 5]);
  4. devolve os vetores válidos, que entram como candidatos EXTRAS junto com os
     100 do cruzamento e da mutação. O Random Forest julga todos juntos (LCB) e
     só os 20 escolhidos são avaliados de verdade.

O LLM NUNCA gasta avaliação real: ele só sugere. O orçamento continua sendo
contado pelo ContadorAvaliacoes da variante A.

COMO O CLAUDE É CHAMADO: pelo Claude Code (comando `claude -p`), com o login
da SUA ASSINATURA (Pro ou Max). Não há chave de API nem cobrança por uso: as
chamadas contam no mesmo limite de uso do chat (janela de 5 horas e limite
semanal). Para garantir isso, o cliente RETIRA do ambiente do Claude Code a
variável ANTHROPIC_API_KEY (e as outras que trocariam a forma de cobrança) e,
antes de começar, confere com `claude auth status` que o login é o da assinatura.
Deixe os "créditos de uso" (usage credits) DESLIGADOS na sua conta: assim,
quando o limite acaba, o script só espera o limite voltar.

Clientes (quem "responde" ao prompt):
  ClienteClaudeCode  o Claude, pelo Claude Code com a assinatura
  ClienteFalso       "LLM falso", grátis, para testar o código e servir de controle:
                     modo "aleatorio" -> vetores sorteados uniformemente em [-5, 5]
                     modo "perturba"  -> cópias das soluções do prompt com ruído
                     modo "invalido"  -> respostas quebradas (para os testes)

Cache: cada resposta do Claude é guardada (pasta cache_llm/, arquivos .jsonl),
indexada pelo prompt. O Claude não é determinístico; com o cache, rodar de novo
com a mesma seed refaz exatamente a mesma execução, sem chamar o Claude.
"""

import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time

import numpy as np

import caminho_projeto  # noqa: F401
from protocolo import LLM as CONFIG_LLM

# Instruções fixas (vão no lugar do prompt de sistema padrão do Claude Code,
# que é longo e voltado a programação: trocar por este deixa cada chamada leve).
PROMPT_SISTEMA = ("Você é o operador de variação de um algoritmo evolutivo multiobjetivo. "
                  "Responda somente com o JSON pedido, sem texto, sem explicação e sem código.")


# ---------------------------------------------------------------------------
# 1. Prompt
# ---------------------------------------------------------------------------
def _nao_dominadas(F):
    """Máscara das soluções não dominadas (minimização)."""
    n = len(F)
    nd = np.ones(n, dtype=bool)
    for i in range(n):
        dom = np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1)
        nd[i] = not dom.any()
    return nd


def montar_prompt(contexto, n_propostas, n_exemplos):
    """O texto enviado ao LLM, pensado para ser CURTO e INFORMATIVO.

    Economia: x com 2 casas decimais (resolução 0,01 em [-5, 5]); os objetivos
    normalizados para [0, 1] dentro da lista (3 casas), em vez dos valores
    brutos do bbob-biobj, que variam em várias ordens de grandeza; uma linha
    por solução, sem rótulos repetidos; resposta pedida como uma lista JSON
    pura, com 2 casas.

    Qualidade: a lista vem ordenada por f1, com a frente atual (não dominadas)
    marcada; o pedido divide as propostas em três papéis (refinar a frente,
    preencher lacunas entre soluções da frente, explorar), o que dá diversidade
    ao conjunto e evita que o LLM devolva só cópias quase iguais.
    Não diz qual é a função: o problema continua caixa-preta para o LLM.
    """
    X, F = np.asarray(contexto["pop_X"], float), np.asarray(contexto["pop_F"], float)
    ordem = np.argsort(F[:, 0])[:n_exemplos]
    X, F = X[ordem], F[ordem]
    amp = np.where(F.max(axis=0) > F.min(axis=0), F.max(axis=0) - F.min(axis=0), 1.0)
    Fn = (F - F.min(axis=0)) / amp
    nd = _nao_dominadas(F)
    inf, sup = contexto["limites"]
    d = contexto["n_var"]
    linhas = [f"{'*' if nd[i] else ' '}{Fn[i, 0]:.3f} {Fn[i, 1]:.3f} | "
              + " ".join(f"{v:.2f}" for v in X[i]) for i in range(len(X))]
    n_ref = n_propostas // 2
    n_lac = n_propostas // 4
    n_exp = n_propostas - n_ref - n_lac
    return (
        f"Minimizar f1 e f2 (caixa-preta, avaliação cara). x tem {d} variáveis em "
        f"[{inf[0]:g}, {sup[0]:g}].\n"
        f"Soluções avaliadas, por f1 (f normalizado na lista: 0 = melhor; * = não dominada):\n"
        f"f1 f2 | x\n" + "\n".join(linhas) + "\n\n"
        f"Proponha {n_propostas} x novos, diferentes dos da lista:\n"
        f"- {n_ref} refinando soluções * (passos pequenos nas variáveis que parecem importar);\n"
        f"- {n_lac} entre soluções * vizinhas, para preencher lacunas da frente;\n"
        f"- {n_exp} exploratórios, em regiões ainda não vistas, que possam estender a frente.\n"
        f"Responda só com uma lista JSON de {n_propostas} listas de {d} números com 2 casas: "
        f"[[...],[...]]"
    )


# ---------------------------------------------------------------------------
# 2. Leitura e validação da resposta
# ---------------------------------------------------------------------------
_LISTA_NUMEROS = re.compile(r"\[\s*-?[\d.eE+-]+(?:\s*,\s*-?[\d.eE+-]+)*\s*\]")


def _tentar_json(texto, abre, fecha):
    try:
        return json.loads(texto[texto.index(abre): texto.rindex(fecha) + 1])
    except (ValueError, TypeError):
        return None


def ler_resposta(texto, n_var, limites):
    """Extrai os vetores da resposta. Devolve (vetores, estatisticas).

    1. tenta ler o JSON: uma lista de listas, ou um objeto {"solucoes": [...]}
       (também funciona com a resposta dentro de ```json ... ``` ou com texto
       em volta);
    2. se falhar (ex.: resposta cortada no meio), pega cada lista de números
       completa que aparecer no texto;
    3. descarta vetores com dimensão errada ou números não finitos;
    4. vetores fora de [-5, 5] são CORRIGIDOS (cortados no limite) e contados.
    """
    inf, sup = np.asarray(limites[0], float), np.asarray(limites[1], float)
    brutos = None
    obj = _tentar_json(texto, "{", "}")
    if isinstance(obj, dict) and isinstance(obj.get("solucoes"), list):
        brutos = obj["solucoes"]
    if brutos is None:
        lst = _tentar_json(texto, "[", "]")
        if isinstance(lst, list) and lst and all(isinstance(v, list) for v in lst):
            brutos = lst
    if brutos is None:
        brutos = []
        for m in _LISTA_NUMEROS.finditer(texto):
            try:
                brutos.append(json.loads(m.group(0)))
            except ValueError:
                pass
    est = dict(lidos=len(brutos), validos=0, invalidos=0, corrigidos=0)
    vetores = []
    for v in brutos:
        try:
            x = np.asarray(v, dtype=float)
        except (ValueError, TypeError):
            est["invalidos"] += 1
            continue
        if x.shape != (n_var,) or not np.all(np.isfinite(x)):
            est["invalidos"] += 1
            continue
        if np.any(x < inf) or np.any(x > sup):
            est["corrigidos"] += 1
            x = np.clip(x, inf, sup)
        vetores.append(x)
        est["validos"] += 1
    return vetores, est


# ---------------------------------------------------------------------------
# 3. Clientes
# ---------------------------------------------------------------------------
# Variáveis que fariam o Claude Code usar outra forma de acesso (e de cobrança)
# no lugar da assinatura. São retiradas do ambiente de cada chamada.
VARIAVEIS_RETIRADAS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL",
                       "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX",
                       "CLAUDE_CODE_USE_FOUNDRY")


def ambiente_assinatura():
    """Cópia do ambiente sem as variáveis que trocariam a assinatura por outra cobrança."""
    env = dict(os.environ)
    for v in VARIAVEIS_RETIRADAS:
        env.pop(v, None)
    return env


def conferir_assinatura(comando="claude"):
    """Confere se o Claude Code está instalado e logado com a assinatura.
    Devolve (ok, mensagem)."""
    caminho = shutil.which(comando)
    if caminho is None:
        return False, ("Não achei o comando 'claude'. Instale o Claude Code e faça login com a "
                       "sua conta (rode 'claude' uma vez no terminal).")
    try:
        r = subprocess.run([caminho, "auth", "status"], capture_output=True, text=True,
                           env=ambiente_assinatura(), timeout=60)
        st = json.loads(r.stdout)
    except (subprocess.SubprocessError, ValueError, OSError) as e:
        return False, f"Não consegui ler 'claude auth status': {e}"
    metodo = st.get("authMethod")
    if metodo != "claude.ai":
        return False, (f"O Claude Code está com login '{metodo}', não com a assinatura. "
                       "Rode 'claude auth login' e entre com a sua conta do Claude (Pro/Max).")
    return True, "Claude Code logado com a assinatura (claude.ai)."


class ClienteClaudeCode:
    """Chama o Claude pelo Claude Code (`claude -p`), com a assinatura.

    Cada chamada é uma pergunta isolada e sem ferramentas:
      --model haiku           o modelo mais leve (gasta menos do limite)
      --effort low            pouco raciocínio antes de responder
      --system-prompt ...     troca o prompt de sistema longo do Claude Code
      --tools ""              nenhuma ferramenta (não lê nem mexe em arquivos)
      --disallowedTools "mcp__*", --strict-mcp-config   nenhum conector
      --safe-mode             não carrega CLAUDE.md, skills, plugins, hooks, memória
      --max-turns 1, --no-session-persistence   uma resposta, nada salvo no histórico
    O prompt vai pela entrada padrão, e o comando roda numa pasta temporária vazia. Opções que a sua versão do Claude Code
    não aceitar são retiradas sozinhas na primeira chamada (e avisadas).

    Limite de uso: se a resposta disser que o limite foi atingido, o cliente
    espera e tenta de novo (por até `espera_max_h` horas).
    """

    OPCIONAIS = ("--effort", "--safe-mode", "--strict-mcp-config")

    def __init__(self, modelo=None, esforco=None, comando="claude", tentativas=3,
                 espera_limite_min=15, espera_max_h=8, timeout_s=300):
        ok, msg = conferir_assinatura(comando)
        if not ok:
            raise RuntimeError(msg)
        self.comando = shutil.which(comando)
        self.modelo = modelo or CONFIG_LLM["modelo"]
        self.esforco = esforco or CONFIG_LLM["esforco"]
        self.tentativas = tentativas
        self.espera_limite_s = espera_limite_min * 60
        self.espera_max_s = espera_max_h * 3600
        self.timeout_s = timeout_s
        self.retiradas = set()
        self.pasta_vazia = tempfile.mkdtemp(prefix="poc_llm_")
        self.nome = nome_cliente_claude(self.modelo, self.esforco)
        self.modelo_usado = None

    def _argumentos(self, prompt):
        # o prompt vai pela entrada padrão (stdin), não como argumento: assim não
        # há limite de tamanho da linha de comando nem problema com quebras de
        # linha no Windows
        a = [self.comando, "-p", "--output-format", "json",
             "--model", self.modelo, "--system-prompt", PROMPT_SISTEMA,
             "--tools", "", "--disallowedTools", "mcp__*",
             "--max-turns", "1", "--no-session-persistence"]
        if "--effort" not in self.retiradas:
            a += ["--effort", self.esforco]
        for op in ("--safe-mode", "--strict-mcp-config"):
            if op not in self.retiradas:
                a.append(op)
        return a

    def _uma_chamada(self, prompt):
        r = subprocess.run(self._argumentos(prompt), input=prompt, capture_output=True, text=True,
                           env=ambiente_assinatura(), cwd=self.pasta_vazia,
                           timeout=self.timeout_s, encoding="utf-8")
        try:
            saida = json.loads(r.stdout)
        except ValueError:
            saida = None
        if r.returncode == 0 and isinstance(saida, dict) and not saida.get("is_error"):
            return saida, None
        erro = (saida.get("result") if isinstance(saida, dict) else None) or r.stderr or r.stdout
        return None, str(erro).strip()

    def responder(self, prompt, contexto=None):
        esperado, falhas = 0.0, 0
        while True:
            saida, erro = self._uma_chamada(prompt)
            if saida is not None:
                if self.modelo_usado is None and isinstance(saida.get("modelUsage"), dict):
                    self.modelo_usado = ", ".join(saida["modelUsage"])
                return saida.get("result") or "", dict(parou_por=saida.get("subtype"))
            baixo = erro.lower()
            opcao = next((op for op in self.OPCIONAIS if op in erro and op not in self.retiradas
                          and ("unknown" in baixo or "invalid" in baixo or "not supported" in baixo)),
                         None)
            if opcao:
                self.retiradas.add(opcao)
                print(f"  [aviso] esta versão do Claude Code não aceitou {opcao}; seguindo sem ela.",
                      flush=True)
                continue
            if "limit" in baixo or "429" in baixo:
                if esperado >= self.espera_max_s:
                    raise RuntimeError(f"limite de uso não voltou em {esperado / 3600:.0f} h: {erro}")
                print(f"  [limite] {erro[:120]} -> esperando {self.espera_limite_s // 60} min "
                      "e tentando de novo...", flush=True)
                time.sleep(self.espera_limite_s)
                esperado += self.espera_limite_s
                continue
            falhas += 1
            if falhas >= self.tentativas:
                raise RuntimeError(erro[:300])
            time.sleep(5 * falhas)


class FaltaNoCache(Exception):
    """A resposta pedida não está no cache (modo 'só cache')."""


def nome_cliente_claude(modelo=None, esforco=None):
    """Nome usado na chave do cache das respostas do Claude."""
    return f"claude-code:{modelo or CONFIG_LLM['modelo']}:{esforco or CONFIG_LLM['esforco']}"


class ClienteSoCache:
    """Reproduz a variante C SÓ com as respostas guardadas em cache_llm/: nunca
    chama o Claude, não precisa do Claude Code nem de login e não gasta limite
    de uso. Se alguma resposta faltar, para com erro (em vez de seguir sem o
    LLM, o que daria um resultado diferente sem avisar)."""

    def __init__(self, modelo=None, esforco=None):
        self.nome = nome_cliente_claude(modelo, esforco)

    def responder(self, prompt, contexto=None):
        raise FaltaNoCache(
            "uma resposta do Claude não está em cache_llm/. Copie a pasta cache_llm/ completa "
            "(a do computador onde a variante C rodou) ou rode com o Claude (--llm claude sem "
            "--so-cache).")


class ClienteFalso:
    """'LLM falso', grátis e determinístico (seed). Responde no mesmo formato
    pedido ao Claude, para o caminho prompt -> resposta -> leitura ser testado
    por inteiro."""

    def __init__(self, seed, modo="aleatorio", sigma=0.3):
        self.rng = np.random.default_rng(seed)
        self.modo = modo
        self.sigma = sigma
        self.nome = f"falso:{modo}"

    def responder(self, prompt, contexto):
        d, (inf, sup) = contexto["n_var"], contexto["limites"]
        k = contexto["n_propostas"]
        if self.modo == "aleatorio":
            X = self.rng.uniform(inf, sup, size=(k, d))
        elif self.modo == "perturba":
            base = contexto["pop_X"][self.rng.integers(len(contexto["pop_X"]), size=k)]
            X = base + self.rng.normal(0, self.sigma, size=(k, d))
        elif self.modo == "invalido":
            return "Desculpe, não consigo ajudar com isso. [1, 2] {quebrado", dict(parou_por="ok")
        else:
            raise ValueError(f"modo desconhecido: {self.modo}")
        return json.dumps(np.round(X, 2).tolist()), dict(parou_por="ok")


# ---------------------------------------------------------------------------
# 4. Cache das respostas
# ---------------------------------------------------------------------------
class CacheRespostas:
    """Guarda cada resposta num arquivo .jsonl (uma linha por chamada), indexada
    pelo hash de (cliente, prompt). Lê TODOS os .jsonl da pasta, para que cada
    processo paralelo escreva no seu próprio arquivo sem conflito."""

    def __init__(self, pasta, arquivo="cache.jsonl"):
        os.makedirs(pasta, exist_ok=True)
        self.caminho = os.path.join(pasta, arquivo)
        self.dados = {}
        for nome in glob.glob(os.path.join(pasta, "*.jsonl")):
            with open(nome, encoding="utf-8") as f:
                for linha in f:
                    if linha.strip():
                        r = json.loads(linha)
                        self.dados[r["chave"]] = r

    @staticmethod
    def chave(nome_cliente, prompt):
        return hashlib.sha256(f"{nome_cliente}\n{prompt}".encode("utf-8")).hexdigest()

    def buscar(self, chave):
        return self.dados.get(chave)

    def guardar(self, chave, texto, info):
        r = dict(chave=chave, texto=texto, info=info)
        self.dados[chave] = r
        with open(self.caminho, "a", encoding="utf-8") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# 5. O operador (é o gerador_extra da variante B)
# ---------------------------------------------------------------------------
class OperadorLLM:
    """Passe uma instância como gerador_extra= do rodar_nsga2_surrogate.

    A cada chamada (uma por geração) monta o prompt, consulta o cache ou o
    cliente, lê e valida a resposta e devolve os vetores. Se o Claude falhar
    mesmo depois das novas tentativas, a geração segue SEM propostas do LLM
    (fica igual a uma geração da variante B) e a falha é contada.
    """

    def __init__(self, cliente, n_propostas=None, n_exemplos=None, cache=None):
        self.cliente = cliente
        self.n_propostas = n_propostas or CONFIG_LLM["n_propostas"]
        self.n_exemplos = n_exemplos or CONFIG_LLM["n_exemplos"]
        self.cache = cache
        self.nome = cliente.nome
        self.est = dict(chamadas=0, do_cache=0, falhas=0, lidos=0, validos=0, invalidos=0,
                        corrigidos=0, tempo_llm_s=0.0)
        self.primeiro_prompt = None

    def __call__(self, contexto):
        contexto = dict(contexto, n_propostas=self.n_propostas)
        prompt = montar_prompt(contexto, self.n_propostas, self.n_exemplos)
        if self.primeiro_prompt is None:
            self.primeiro_prompt = prompt
        self.est["chamadas"] += 1
        chave = CacheRespostas.chave(self.cliente.nome, prompt) if self.cache else None
        guardado = self.cache.buscar(chave) if self.cache else None
        if guardado is not None:
            texto = guardado["texto"]
            self.est["do_cache"] += 1
        else:
            t0 = time.perf_counter()
            try:
                texto, info = self.cliente.responder(prompt, contexto)
            except FaltaNoCache:
                raise
            except Exception as e:  # noqa: BLE001  (a execução continua sem o LLM)
                self.est["falhas"] += 1
                print(f"  [aviso] chamada ao LLM falhou na geração {contexto['geracao']}: {e}",
                      flush=True)
                return []
            self.est["tempo_llm_s"] += time.perf_counter() - t0
            if self.cache:
                self.cache.guardar(chave, texto, info)
        vetores, e = ler_resposta(texto, contexto["n_var"], contexto["limites"])
        for k in ("lidos", "validos", "invalidos", "corrigidos"):
            self.est[k] += e[k]
        return vetores[: self.n_propostas]


def criar_operador(tipo, seed, pasta_cache="cache_llm", arquivo_cache="cache.jsonl",
                   cliente_claude=None, so_cache=False):
    """tipo: 'claude', 'falso-aleatorio' ou 'falso-perturba'.
    cliente_claude: reaproveita um ClienteClaudeCode já criado (evita conferir o
    login a cada execução).
    so_cache: com tipo 'claude', usa só as respostas guardadas (nunca chama o Claude)."""
    if tipo == "claude" and so_cache:
        return OperadorLLM(ClienteSoCache(), cache=CacheRespostas(pasta_cache, arquivo_cache))
    if tipo == "claude":
        return OperadorLLM(cliente_claude or ClienteClaudeCode(),
                           cache=CacheRespostas(pasta_cache, arquivo_cache))
    if tipo.startswith("falso-"):
        return OperadorLLM(ClienteFalso(seed, modo=tipo.split("-", 1)[1]))
    raise ValueError(f"tipo de LLM desconhecido: {tipo}")


if __name__ == "__main__":
    # Demonstração grátis: f1, D = 10, instância 1, com o LLM FALSO ("perturba"),
    # mostrando o prompt da primeira geração e quantas propostas o RF escolheu.
    from coco_utils import rodar_no_bbob, ler_resultados_finais
    from nsga2_surrogate import rodar_nsga2_surrogate, SurrogateRF
    from protocolo import PROTOCOLO_BBOB as P, SURROGATE, N_CANDIDATOS_FASE3, orcamento, \
        seed_da_instancia

    ultimo = {}

    def otimizador(problema, orc, seed):
        op = criar_operador("falso-perturba", seed)
        r = rodar_nsga2_surrogate(
            problema, tam_pop=P["tam_pop"], n_candidatos=N_CANDIDATOS_FASE3,
            n_inicial=P["n_inicial"], orcamento=orc, seed=seed,
            surrogate=SurrogateRF(seed, n_arvores=SURROGATE["n_arvores"], alvo=SURROGATE["alvo"]),
            preselecao=SURROGATE["preselecao"], k_lcb=SURROGATE["k_lcb"], gerador_extra=op)
        ultimo.update(r=r, op=op)

    pasta = rodar_no_bbob(otimizador, "demo_C_falso", funcoes=[1], dimensoes=[10], instancias=[1],
                          orcamento=orcamento, seed=seed_da_instancia, progresso=False)
    r, op = ultimo["r"], ultimo["op"]
    print("Prompt da geração 1 (o que o Claude receberia):\n" + "-" * 70)
    print(op.primeiro_prompt)
    print("-" * 70)
    print(f"({len(op.primeiro_prompt)} caracteres)")
    escolhidos = sum(h["n_extra_escolhidos"] for h in r["historico"])
    avaliados = r["avaliacoes"] - P["n_inicial"]
    print(f"\nChamadas: {op.est['chamadas']} | propostas válidas: {op.est['validos']} | "
          f"escolhidas pelo RF e avaliadas: {escolhidos} de {avaliados} avaliações")
    print(f"delta_HV final (COCO): {ler_resultados_finais(pasta)[0]['delta_hv']:.3f} "
          f"(variante B: 0.139; variante A: 0.215)")
