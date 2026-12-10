"""Caminhos e leitura dos dados, partilhados por TODOS os scripts (TrOCR, PyLaia, avaliação).

Só usa a biblioteca padrão, para funcionar nos dois ambientes (arquivoia e pylaia).

Uso num script que esteja em research/<pasta>/<subpasta>/script.py:
    import os, sys
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    from pipeline.paths import CSV, LINHAS, conjunto
(em research/<pasta>/script.py, basta um "..")

A pasta dos dados pode ficar noutro disco: define a variável de ambiente ARQUIVOIA_DATA.
    Windows:  set ARQUIVOIA_DATA=D:\\arquivoia\\data
"""
import json
import os

## research/ (esta pasta é research/pipeline/)
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

## dados de entrada (fora do git)
DATASET = os.path.join(RAIZ, "dataset")  # dataset/Batismos/<registo>/{images,labels}
DATA = os.environ.get("ARQUIVOIA_DATA", os.path.join(RAIZ, "data"))
DATASET_PROCESSED = os.path.join(DATA, "dataset_processed")
IMGS = os.path.join(DATASET_PROCESSED, "images")  # image_N.jpg + variações
LABELS = os.path.join(DATASET_PROCESSED, "labels")  # label_N.txt + variações
LINHAS = os.path.join(DATA, "linhas")  # recortes das linhas (pN_corpo_l00.png, ...)
SEG_CACHE = os.path.join(DATA, "seg_cache")  # caixas do Kraken por página
CSV = os.path.join(DATA, "csv")
LINHAS_JSON = os.path.join(CSV, "linhas.json")
SPLIT_JSON = os.path.join(CSV, "split.json")
PYLAIA_DATA = os.path.join(DATA, "pylaia")  # images/, syms.txt, train/val/test.txt, info.json

## modelos (fora do git, exceto o blla.pt)
MODELS = os.path.join(RAIZ, "models")
BLLA = os.path.join(MODELS, "blla.pt")  # modelo de segmentação do Kraken
TROCR_MODEL = os.path.join(MODELS, "trocr")  # checkpoints do treino
TROCR_FINAL = os.path.join(MODELS, "trocr-final")  # modelo final usado na inferência
PYLAIA_MODEL = os.path.join(MODELS, "pylaia")

## previsões e métricas de cada modelo (results/predictions_<modelo>_<conjunto>.tsv)
RESULTS = os.path.join(RAIZ, "results")


def predictions_path(modelo, nome="test"):
    return os.path.join(RESULTS, f"predictions_{modelo}_{nome}.tsv")


def ler_json(path):
    with open(path, encoding="utf-8") as fp:
        return json.load(fp)


def conjunto(nome, com_aug=False):
    """Linhas do conjunto `nome` ("train", "val" ou "test").

    REGRA: as variações da augmentation (variante != "") só entram no TREINO e só se
    com_aug=True. Validação e teste usam sempre e só as imagens originais."""
    if nome not in ("train", "val", "test"):
        raise ValueError(f"conjunto desconhecido: {nome}")
    split = ler_json(SPLIT_JSON)
    paginas = {str(p) for p in split[nome]}
    aceita_aug = com_aug and nome == "train"
    return [l for l in ler_json(LINHAS_JSON)
            if str(l["pagina"]) in paginas and (aceita_aug or l.get("variante", "") == "")]
