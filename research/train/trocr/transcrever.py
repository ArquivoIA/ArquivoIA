# Transcreve uma página nova: segmenta (Kraken) -> separa corpo e margem -> lê cada linha (TrOCR)
# -> marca para revisão as linhas com pouca confiança -> devolve JSON e .txt no formato das labels.
#
# Uso (env arquivoia, na pasta research/):
#   python train/trocr/transcrever.py caminho/para/imagem.jpg [outra.jpg ...]
import os, sys, json
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
## o modelo e o ler_linha estão em train/trocr/predict.py (mesma pasta deste script)
from predict import ler_linha
from pipeline.paths import RAIZ
from pipeline.kraken_compat import segmentar  # Kraken que também funciona no Windows
## a mesma separação corpo/margem usada para criar os dados de treino
from pipeline.segmentation import bbox, cx, cy, uniao, separar_colunas

LIMIAR = 0.8  # abaixo disto a linha fica com "rever": true
SAIDA = os.path.join(RAIZ, "outputs")


def transcrever_pagina(img, limiar=LIMIAR):
    """img: PIL.Image. Devolve um dict com as linhas (corpo + margem), confianças e o que rever."""
    img = img.convert("RGB")
    caixas = [bbox(l.boundary) for l in segmentar(img).lines]
    corpo_cx, esq_cx, dir_cx, cortar = separar_colunas(caixas)
    if not corpo_cx:
        return {"lado_margem": None, "n_linhas": 0, "n_rever": 0, "linhas": [],
                "aviso": "nenhuma linha detetada"}

    ## numa página nova não há label: o lado da margem é onde houver mais notas
    margem_cx = [(c, "esquerda") for c in esq_cx] + [(c, "direita") for c in dir_cx]
    lado = None if not margem_cx else ("esquerda" if len(esq_cx) >= len(dir_cx) else "direita")

    recorte = lambda c: img.crop(tuple(round(v) for v in c))

    ## LER O CORPO
    linhas = []
    for i, c in enumerate(corpo_cx):
        c = cortar(c)
        texto, conf = ler_linha(recorte(c))
        linhas.append({"linha": i, "corpo": texto, "conf_corpo": round(conf, 3),
                       "bbox_corpo": [round(v) for v in c],
                       "margem": "", "conf_margem": None, "bbox_margem": None})

    ## LER A MARGEM e associar à linha do corpo à mesma altura
    por_linha = {}
    for c, lado_c in margem_cx:
        i = min(range(len(corpo_cx)), key=lambda k: abs(cy(corpo_cx[k]) - cy(c)))
        por_linha.setdefault((i, lado_c), []).append(c)

    for (i, _), cs in sorted(por_linha.items()):
        caixa = uniao(cs)
        texto, conf = ler_linha(recorte(caixa))
        e = linhas[i]
        e["margem"] = (e["margem"] + " " + texto).strip()
        e["conf_margem"] = round(conf if e["conf_margem"] is None else min(conf, e["conf_margem"]), 3)
        e["bbox_margem"] = [round(v) for v in caixa]

    ## VERIFICAÇÃO: marcar o que tem pouca confiança
    for e in linhas:
        e["rever"] = e["conf_corpo"] < limiar or (e["conf_margem"] is not None and e["conf_margem"] < limiar)

    return {"lado_margem": lado, "n_linhas": len(linhas),
            "n_rever": sum(e["rever"] for e in linhas), "linhas": linhas}


def para_txt(res):
    """Reconstrói o texto no mesmo formato das labels (margem e corpo separados por tab)."""
    out = []
    for e in res["linhas"]:
        if res["lado_margem"] == "esquerda":
            out.append(f"{e['margem']:<15}\t{e['corpo']}")
        else:
            out.append(f"\t{e['corpo']:<70}\t{e['margem']}".rstrip())
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Uso: python train/trocr/transcrever.py imagem.jpg [outra.jpg ...]")
    ## a consola do Windows pode não ser UTF-8: evita erro ao imprimir acentos/emojis
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(SAIDA, exist_ok=True)

    for caminho in sys.argv[1:]:
        res = transcrever_pagina(Image.open(caminho))
        nome = os.path.splitext(os.path.basename(caminho))[0]

        with open(os.path.join(SAIDA, f"{nome}.json"), "w", encoding="utf-8") as fp:
            json.dump(res, fp, ensure_ascii=False, indent=1)
        with open(os.path.join(SAIDA, f"{nome}.txt"), "w", encoding="utf-8") as fp:
            fp.write(para_txt(res))

        print(f"✅ {caminho}: {res['n_linhas']} linhas, {res['n_rever']} para rever "
              f"-> {os.path.join(SAIDA, nome)}.json e .txt")
        for e in res["linhas"]:
            if e["rever"]:
                print(f"   ⚠️ linha {e['linha']}: [{e['margem']}] {e['corpo']}")
