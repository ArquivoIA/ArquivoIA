import os, re, random, json

## caminhos a partir da pasta research/ (funciona em Windows/Mac/Linux e de qualquer pasta)
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMGS = os.path.join(RAIZ, "data", "dataset_processed", "images")
CSV = os.path.join(RAIZ, "data", "csv")

if __name__ == "__main__":
    ## só ficheiros image_N*.jpg (ignora Thumbs.db, desktop.ini, .DS_Store, ...)
    originais = sorted({m.group(1) for f in os.listdir(IMGS) if (m := re.match(r"image_(\d+)", f))}, key=int)

    random.seed(42)
    random.shuffle(originais)
    split = {"test": originais[:5], "val": originais[5:10], "train": originais[10:]}

    os.makedirs(CSV, exist_ok=True)
    with open(os.path.join(CSV, "split.json"), "w", encoding="utf-8") as fp:
        json.dump(split, fp, indent=2)
    print({k: len(v) for k, v in split.items()})
