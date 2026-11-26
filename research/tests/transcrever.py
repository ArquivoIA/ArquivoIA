# tests/transcrever.py
# Transcreve uma página nova: segmenta (Kraken) -> separa corpo e margem -> lê cada linha (TrOCR)
# -> marca para revisão as linhas com pouca confiança -> devolve JSON e .txt no formato das labels.
#
# Uso:  python transcrever.py caminho/para/imagem.jpg [outra.jpg ...]
import os, sys, json
from PIL import Image
## o modelo e o ler_linha estão em train/inference.py
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train"))
from inference import ler_linha, RAIZ
from kraken_compat import segmentar  # Kraken que também funciona no Windows

LIMIAR = 0.8  # abaixo disto a linha fica com "rever": true
SAIDA = os.path.join(RAIZ, "outputs")


def bbox(poly):
    xs, ys = zip(*poly)
    return (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))


cx = lambda c: (c[0] + c[2]) / 2
cy = lambda c: (c[1] + c[3]) / 2
uniao = lambda cs: (min(c[0] for c in cs), min(c[1] for c in cs),
                    max(c[2] for c in cs), max(c[3] for c in cs))


def transcrever_pagina(img, limiar=LIMIAR):
    """img: PIL.Image. Devolve um dict com as linhas (corpo + margem), confianças e o que rever."""
    img = img.convert("RGB")
    caixas = [bbox(l.boundary) for l in segmentar(img).lines]
    if not caixas:
        return {"lado_margem": None, "n_linhas": 0, "n_rever": 0, "linhas": [],
                "aviso": "nenhuma linha detetada"}

    ## mesma lógica do segmentation.py: a coluna do corpo vem das linhas largas
    larg_max = max(c[2] - c[0] for c in caixas)
    largas = [c for c in caixas if c[2] - c[0] > 0.5 * larg_max]
    x0, x1 = min(c[0] for c in largas), max(c[2] for c in largas)

    corpo_cx = sorted([c for c in caixas if x0 <= cx(c) <= x1], key=cy)
    margem_cx = [c for c in caixas if not (x0 <= cx(c) <= x1)]

    ## numa página nova não há label: o lado da margem é onde houver mais notas
    esq = sum(cx(c) < x0 for c in margem_cx)
    lado = None if not margem_cx else ("esquerda" if esq >= len(margem_cx) - esq else "direita")

    ## LER O CORPO
    linhas = []
    for i, c in enumerate(corpo_cx):
        texto, conf = ler_linha(img.crop(c))
        linhas.append({"linha": i, "corpo": texto, "conf_corpo": round(conf, 3), "bbox_corpo": list(c),
                       "margem": "", "conf_margem": None, "bbox_margem": None})

    ## LER A MARGEM e associar à linha do corpo à mesma altura
    por_linha = {}
    for c in margem_cx:
        i = min(range(len(corpo_cx)), key=lambda k: abs(cy(corpo_cx[k]) - cy(c)))
        lado_c = "esquerda" if cx(c) < x0 else "direita"
        por_linha.setdefault((i, lado_c), []).append(c)

    for (i, _), cs in sorted(por_linha.items()):
        caixa = uniao(cs)
        texto, conf = ler_linha(img.crop(caixa))
        e = linhas[i]
        e["margem"] = (e["margem"] + " " + texto).strip()
        e["conf_margem"] = round(conf if e["conf_margem"] is None else min(conf, e["conf_margem"]), 3)
        e["bbox_margem"] = list(caixa)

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
        raise SystemExit("Uso: python transcrever.py imagem.jpg [outra.jpg ...]")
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
