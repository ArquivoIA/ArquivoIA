# Lê com o PyLaia os recortes de linhas que estão numa pasta. Feito para a API, que corre noutro
# ambiente (o PyLaia precisa do env pylaia, Python 3.10) e chama este script num processo à parte.
#
# Uso (env pylaia):
#   python train\pylaia\ler_linhas.py --modelo models\export\arquivoia-modelos\pylaia --altura 128 ^
#          --imagens pasta_com_pngs --saida resultado.json
#
# --modelo: a pasta pylaia/ do exportar_modelos.py (model, modelo.ckpt, syms.txt)
# --imagens: recortes das linhas (PNG, como os do pipeline/segmentation.py, com máscara)
# -> resultado.json: {"<nome do png sem extensão>": {"texto": ..., "confianca": ...}, ...}
#
# O pré-processamento é o do prepare_dataset.py: tons de cinzento + altura fixa.
import argparse
import json
import os
import subprocess
import sys
import tempfile

from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
## as mesmas ferramentas do train.py e do predict.py (nesta pasta)
from train import comando, configuracao
from predict import ler_saida

LANCZOS = getattr(Image, "Resampling", Image).LANCZOS


def gpus():
    try:
        import torch
        return 1 if torch.cuda.is_available() else 0
    except Exception:
        return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="PyLaia sobre uma pasta de recortes de linhas.")
    ap.add_argument("--modelo", required=True, help="pasta com model, modelo.ckpt e syms.txt")
    ap.add_argument("--altura", type=int, required=True, help="altura usada no treino (info.json / manifest.json)")
    ap.add_argument("--imagens", required=True)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  ## consola do Windows

    modelo = os.path.abspath(args.modelo)
    for f in ("model", "modelo.ckpt", "syms.txt"):
        if not os.path.exists(os.path.join(modelo, f)):
            raise SystemExit(f"❌ falta {os.path.join(modelo, f)} (ver exportar_modelos.py)")

    trabalho = tempfile.mkdtemp(prefix="pylaia_")
    pasta = os.path.join(trabalho, "imagens")
    os.makedirs(pasta)

    ## 1. imagens: tons de cinzento + altura fixa (como no prepare_dataset.py)
    ids = []
    for f in sorted(os.listdir(args.imagens)):
        if not f.lower().endswith(".png"):
            continue
        img = Image.open(os.path.join(args.imagens, f)).convert("L")
        w, h = img.size
        img.resize((max(1, round(w * args.altura / h)), args.altura), LANCZOS).save(os.path.join(pasta, f))
        ids.append(os.path.splitext(f)[0])
    if not ids:
        json.dump({}, open(args.saida, "w", encoding="utf-8"))
        raise SystemExit(0)
    lista = os.path.join(trabalho, "ids.txt")
    with open(lista, "w", encoding="utf-8") as fp:
        fp.write("\n".join(ids) + "\n")

    ## 2. configuração do decode (as mesmas opções do predict.py)
    exe = comando("pylaia-htr-decode-ctc")
    base = {"syms": os.path.join(modelo, "syms.txt"), "img_list": lista, "img_dirs": [pasta]}
    pedidas = {
        "common": {"train_path": modelo, "model_filename": "model", "experiment_dirname": ".",
                   "checkpoint": os.path.join(modelo, "modelo.ckpt")},
        "data": {"batch_size": args.batch, "color_mode": "L", "num_workers": 0},
        "decode": {"use_symbols": True, "convert_spaces": True, "input_space": "<space>",
                   "output_space": " ", "join_string": "", "separator": " ",
                   "print_line_confidence_scores": True},
        "logging": {"filepath": os.path.join(trabalho, "decode.log"), "overwrite": True,
                    "to_stderr_level": "ERROR"},
        "trainer": {"gpus": gpus()},
    }
    avisos = []
    cfg_path = os.path.join(trabalho, "decode.yaml")
    cfg = configuracao(exe, base, pedidas, cfg_path, avisos)
    for a in avisos:
        print("⚠️", a, file=sys.stderr)

    ## 3. descodificar
    r = subprocess.run([*exe, "--config", cfg_path], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print(r.stderr[-3000:], file=sys.stderr)
        raise SystemExit(f"❌ pylaia-htr-decode-ctc falhou (código {r.returncode})")
    com_conf = bool(cfg.get("decode", {}).get("print_line_confidence_scores"))
    conhecidos = set(ids)
    prev = ler_saida([l for l in r.stdout.splitlines() if l.split(" ", 1)[0] in conhecidos], com_conf)

    with open(args.saida, "w", encoding="utf-8") as fp:
        json.dump({i: {"texto": t, "confianca": c} for i, (t, c) in prev.items()}, fp, ensure_ascii=False)
