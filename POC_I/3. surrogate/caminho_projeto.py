"""
caminho_projeto.py — Encontra as pastas do benchmark e do baseline e as deixa
disponíveis para os imports.

As pastas ficam ao lado desta, dentro de POC_I. Elas são encontradas pelo
conteúdo (e não pelo nome), então podem ser renomeadas:
  - benchmark: a pasta que tem coco_utils.py e protocolo.py
  - baseline:  a pasta que tem nsga2_baseline.py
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
PASTA_BASELINE = _achar("nsga2_baseline.py")
for _p in (PASTA_BENCHMARK, PASTA_BASELINE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
