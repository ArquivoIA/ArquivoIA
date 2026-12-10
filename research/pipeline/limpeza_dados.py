"""Processamento de dados — versão script do notebook limpeza-dados.ipynb.

1. Organização: junta as imagens e labels de todos os registos (batismos,
   casamentos, óbitos) numa só pasta, com nomes sequenciais, e gera o CSV
   de mapeamento.
2. Data augmentation: cria 4 variações de brilho/contraste de cada imagem
   original, com a label correspondente.

Uso:
    python pipeline/limpeza_dados.py                       (na pasta research/)
    python pipeline/limpeza_dados.py --base C:\\caminho\\para\\research
    python pipeline/limpeza_dados.py --sem-augmentation
"""

import argparse
import csv
import os
import re
import sys

import cv2
import pandas as pd

EXTENSOES_IMAGEM = (".jpg", ".jpeg", ".png")

## SÓ AS ORIGINAIS (image_N), para não aumentar as já aumentadas
ORIGINAL = re.compile(r"^image_\d+\.(jpg|png)$")

## VARIAÇÕES DO BRILHO E DO CONTRASTE: (sufixo, alpha, beta)
# alpha controla o CONTRASTE (1.0 = sem alteração)
# beta controla o BRILHO (0 = sem alteração)
VARIACOES = [
    ("1_1", 1.0, -50),
    ("1_2", 1.0, 50),
    ("2_1", 0.5, 0),
    ("2_2", 1.5, 0),
]


def configurar_pastas(base):
    pastas = {
        "tipos": {
            "batismos": os.path.join(base, "dataset", "Batismos"),
            "casamentos": os.path.join(base, "dataset", "Casamentos"),
            "obitos": os.path.join(base, "dataset", "Obitos"),
        },
        "imagens": os.path.join(base, "data", "dataset_processed", "images"),
        "labels": os.path.join(base, "data", "dataset_processed", "labels"),
        "csv_dir": os.path.join(base, "data", "csv"),
    }
    pastas["csv"] = os.path.join(pastas["csv_dir"], "mapping.csv")

    os.makedirs(pastas["imagens"], exist_ok=True)
    os.makedirs(pastas["labels"], exist_ok=True)
    os.makedirs(pastas["csv_dir"], exist_ok=True)

    print(
        f"Pastas configuradas:\n- Imagens: {pastas['imagens']}\n"
        f"- Labels: {pastas['labels']}\n- CSV: {pastas['csv']}"
    )
    return pastas


# ---------------------------------------------------------------------------
# ORGANIZAÇÃO DOS DADOS
# ---------------------------------------------------------------------------

def organizar_tipo(tipo, pasta_tipo, pastas, writer, counter):
    """Percorre todos os registos (ex: podentes-1910) de um tipo e copia imagens + labels.
    Devolve o contador atualizado, para a numeração continuar no tipo seguinte."""
    inicio = counter
    sem_label = []

    if not os.path.isdir(pasta_tipo):
        print(f"⚠️  Pasta não encontrada, a saltar: {pasta_tipo}")
        return counter

    for registo in sorted(os.listdir(pasta_tipo)):
        image_dir = os.path.join(pasta_tipo, registo, "images")
        label_dir = os.path.join(pasta_tipo, registo, "labels")
        if not os.path.isdir(image_dir):
            continue

        for file in sorted(os.listdir(image_dir)):
            if not file.lower().endswith(EXTENSOES_IMAGEM):
                continue

            img_path = os.path.join(image_dir, file)
            ## (alguns registos usam "xxx-image-001.jpg" -> "xxx-label-001.txt")
            stem = file.rsplit(".", 1)[0]
            candidatos = [stem + ".txt", stem.replace("image", "label") + ".txt"]
            label_path = next(
                (os.path.join(label_dir, n) for n in candidatos
                 if os.path.exists(os.path.join(label_dir, n))),
                os.path.join(label_dir, candidatos[0]),
            )

            ## RENOMEAR (numeração contínua entre tipos)
            new_name = f"image_{counter}.jpg"
            new_label = f"label_{counter}.txt"
            output_img_path = os.path.join(pastas["imagens"], new_name)
            output_label_path = os.path.join(pastas["labels"], new_label)

            img = cv2.imread(img_path)
            if img is None:
                print(f"⚠️  Não consegui ler: {img_path}")
                continue
            cv2.imwrite(output_img_path, img)

            if os.path.exists(label_path):
                with open(label_path, "r", encoding="utf-8") as f:
                    content = f.read()
                with open(output_label_path, "w", encoding="utf-8") as f:
                    f.write(content)
            else:
                sem_label.append(img_path)

            writer.writerow([new_name, new_label])
            counter += 1

    print(f"✅ {tipo}: {counter - inicio} imagens organizadas")
    for path in sem_label:
        print(f"   ⚠️  sem label: {path}")

    return counter


def limpar_saida(pastas):
    """Apaga a saída anterior (para não ficarem ficheiros antigos com outros nomes)."""
    for pasta_saida in (pastas["imagens"], pastas["labels"]):
        for f in os.listdir(pasta_saida):
            caminho = os.path.join(pasta_saida, f)
            if os.path.isfile(caminho):
                os.remove(caminho)


def organizar(pastas):
    limpar_saida(pastas)

    with open(pastas["csv"], mode="w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["image", "annotation_image"])

        counter = 1
        for tipo, pasta in pastas["tipos"].items():
            counter = organizar_tipo(tipo, pasta, pastas, writer, counter)

    print(f"\nTotal: {counter - 1} imagens. Mapeamento guardado em: {pastas['csv']}")
    return counter - 1


# ---------------------------------------------------------------------------
# DATA AUGMENTATION
# ---------------------------------------------------------------------------

def ajustar_augmentation(image, alpha=1.0, beta=0):
    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)


def augmentation(pastas):
    input_folder = pastas["imagens"]
    label_folder = pastas["labels"]
    csv_path = pastas["csv"]

    if os.path.exists(csv_path):
        df_existing = pd.read_csv(csv_path)
    else:
        df_existing = pd.DataFrame(columns=["image", "annotation_image"])
    existentes = set(df_existing["image"])

    data = []
    for filename in sorted(os.listdir(input_folder)):
        if not ORIGINAL.match(filename):
            continue

        img_path = os.path.join(input_folder, filename)
        image = cv2.imread(img_path)
        if image is None:
            print(f"⚠️  Não consegui ler: {img_path}")
            continue

        base_name = os.path.splitext(filename)[0]            # image_N
        label_base = base_name.replace("image", "label", 1)  # label_N
        original_label = os.path.join(label_folder, f"{label_base}.txt")

        content = None
        if os.path.exists(original_label):
            with open(original_label, "r", encoding="utf-8") as f:
                content = f.read()
        else:
            print(f"⚠️ Label não encontrada: {label_base}.txt")

        for var_name, alpha, beta in VARIACOES:
            aug_img = ajustar_augmentation(image, alpha, beta)

            new_name = f"{base_name}_{var_name}.jpg"
            cv2.imwrite(os.path.join(input_folder, new_name), aug_img)

            new_label_name = f"{label_base}_{var_name}.txt"
            if content is not None:
                with open(os.path.join(label_folder, new_label_name), "w", encoding="utf-8") as f:
                    f.write(content)

            if new_name not in existentes:
                data.append({"image": new_name, "annotation_image": new_label_name})

    df_final = pd.concat([df_existing, pd.DataFrame(data)], ignore_index=True)
    df_final.to_csv(csv_path, index=False)

    print(f"✅ Augmentation concluída! ({len(data)} novas imagens)")


def main():
    parser = argparse.ArgumentParser(description="Organização + data augmentation do dataset.")
    parser.add_argument(
        "--base",
        default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        help="Pasta base que contém dataset/ e data/ (por omissão: research/).",
    )
    parser.add_argument(
        "--sem-augmentation",
        action="store_true",
        help="Só organiza os dados, sem gerar as variações.",
    )
    args = parser.parse_args()

    pastas = configurar_pastas(args.base)
    total = organizar(pastas)
    if total == 0:
        print("❌ Nenhuma imagem encontrada. Verifica a pasta dataset/.")
        sys.exit(1)

    if not args.sem_augmentation:
        augmentation(pastas)


if __name__ == "__main__":
    main()
