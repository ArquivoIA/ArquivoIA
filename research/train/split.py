import os, re, random, json

IMGS = "../data/dataset_processed/images"
originais = sorted({re.match(r"image_(\d+)", f).group(1) for f in os.listdir(IMGS)}, key=int)

random.seed(42)
random.shuffle(originais)
split = {"test": originais[:5], "val": originais[5:10], "train": originais[10:]}

json.dump(split, open("../data/csv/split.json", "w"), indent=2)
print({k: len(v) for k, v in split.items()})