"""
caminho_projeto.py — Encontra as outras pastas do projeto (ao lado desta, dentro de POC_I)
pelo conteúdo, e põe o benchmark no caminho dos imports.
"""

import os
import sys

_AQUI = os.path.dirname(os.path.abspath(__file__))
_PAI = os.path.dirname(_AQUI)


def _achar(*arquivos):
    for nome in sorted(os.listdir(_PAI)):
        pasta = os.path.join(_PAI, nome)
        if pasta != _AQUI and all(os.path.isfile(os.path.join(pasta, a)) for a in arquivos):
            return pasta
    raise FileNotFoundError(f"Não achei, ao lado desta pasta, a pasta que tem {arquivos}.")


PASTA_BENCHMARK = _achar("coco_utils.py", "protocolo.py")
PASTA_COMPARACAO = _achar("experimento_ab.py")
PASTA_LLM = _achar("experimento_c.py")
if PASTA_BENCHMARK not in sys.path:
    sys.path.insert(0, PASTA_BENCHMARK)
