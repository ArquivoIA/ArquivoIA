# Prepara o dataset do PyLaia a partir de linhas.json + split.json + recortes das linhas
# (env pylaia, Python 3.10).
#
# Uso, na pasta research/ (Anaconda Prompt):
#   conda activate pylaia
#   python train\pylaia\prepare_dataset.py                 (altura 128 px)
#   python train\pylaia\prepare_dataset.py --altura 64
#   python train\pylaia\prepare_dataset.py --refazer       (volta a converter todas as imagens)
#
# Gera em data/pylaia/:
#   images/<id>.png       cada linha em tons de cinzento, com ALTURA FIXA e a proporção mantida
#   syms.txt              "<ctc> 0", "<space> 1", depois um símbolo por linha com o seu índice
#   train.txt             "<id> s y m b o l o s" — com as variações da augmentation
#   val.txt / test.txt    o mesmo, SÓ com as imagens originais
#   val_ids.txt / test_ids.txt   lista de ids, para o pylaia-htr-decode-ctc
#   info.json             altura usada, nº de símbolos e de linhas (para o treino ler)
#
# <id> = nome do recorte sem extensão (ex: p21_corpo_l00). Ao PyLaia passa-se a pasta
# data/pylaia/images como img_dirs e a mesma altura em --fixed_input_height.
import argparse
import json
import os
import re
import sys
import unicodedata
from collections import Counter

from PIL import Image  # vem com o pylaia

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from pipeline.paths import LINHAS, PYLAIA_DATA, SPLIT_JSON, ler_json, conjunto

CTC, ESPACO = "<ctc>", "<space>"
IMAGENS = os.path.join(PYLAIA_DATA, "images")
## Pillow >= 9.1 tem Image.Resampling; as versões antigas têm as constantes em Image
LANCZOS = getattr(Image, "Resampling", Image).LANCZOS


## ---------------------------------------------------------------- TEXTO

def normalizar(texto):
    """NFC (acentos compostos: "ã" é 1 símbolo, não "a" + "~") e espaços simples."""
    texto = unicodedata.normalize("NFC", texto)
    return " ".join(texto.split())  ## tabs, espaços duplos, NBSP -> um espaço


def simbolos(texto):
    return [ESPACO if c == " " else c for c in texto]


## ---------------------------------------------------------------- IMAGENS

def converter_imagem(origem, destino, altura):
    """Tons de cinzento + altura fixa (largura proporcional). Devolve (largura, altura) final."""
    img = Image.open(origem).convert("L")
    w, h = img.size
    largura = max(1, round(w * altura / h))
    img.resize((largura, altura), LANCZOS).save(destino)
    return largura, altura


def preparar(nome, com_aug, args, erros, larguras):
    """Converte as imagens do conjunto e devolve [(id, texto)] já verificado."""
    out, vistos = [], set()
    for it in conjunto(nome, com_aug=com_aug):
        f = it["ficheiro"]
        img_id = os.path.splitext(f)[0]
        texto = normalizar(it["texto"])
        origem = os.path.join(LINHAS, f)
        destino = os.path.join(IMAGENS, img_id + ".png")

        if not os.path.exists(origem):
            erros.append(f"[{nome}] imagem em falta: {f}"); continue
        if not texto:
            erros.append(f"[{nome}] transcrição vazia: {f}"); continue
        if img_id in vistos:
            erros.append(f"[{nome}] id duplicado: {img_id}"); continue
        if " " in img_id:
            erros.append(f"[{nome}] id com espaços (o PyLaia separa por espaços): {img_id}"); continue

        try:
            if args.refazer or not os.path.exists(destino) or os.path.getmtime(destino) < os.path.getmtime(origem):
                w, _ = converter_imagem(origem, destino, args.altura)
            else:
                w = Image.open(destino).size[0]
        except Exception as e:  ## imagem corrompida
            erros.append(f"[{nome}] não consegui ler {f}: {e}"); continue

        ## o CTC precisa de pelo menos ~1 coluna por símbolo depois da CNN (que reduz a largura)
        if w < len(texto) * 2:
            erros.append(f"[{nome}] imagem estreita demais para o texto ({w}px, {len(texto)} car.): {f}")
            continue

        vistos.add(img_id)
        larguras.append(w)
        out.append((img_id, texto))
    return out


def escrever_tabela(path, itens):
    with open(path, "w", encoding="utf-8", newline="\n") as fp:
        for img_id, texto in itens:
            fp.write(img_id + " " + " ".join(simbolos(texto)) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepara o dataset do PyLaia.")
    parser.add_argument("--altura", type=int, default=128,
                        help="altura fixa das linhas em px (usar o mesmo em --fixed_input_height)")
    parser.add_argument("--refazer", action="store_true", help="volta a converter todas as imagens")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  ## consola do Windows
    os.makedirs(IMAGENS, exist_ok=True)

    ## a altura mudou desde a última vez? então as imagens antigas não servem
    info_path = os.path.join(PYLAIA_DATA, "info.json")
    if os.path.exists(info_path) and ler_json(info_path).get("altura") != args.altura:
        print(f"-> A altura mudou para {args.altura}px: a converter todas as imagens de novo")
        args.refazer = True

    ## 1. NÃO HÁ PÁGINAS EM MAIS DE UM CONJUNTO (fuga de dados)
    split = ler_json(SPLIT_JSON)
    pags = {k: {str(p) for p in v} for k, v in split.items()}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        comum = pags[a] & pags[b]
        if comum:
            raise SystemExit(f"❌ Fuga de dados: páginas {sorted(comum)} estão em '{a}' e em '{b}'. Corre o pipeline/split.py.")

    ## 2. IMAGENS + TRANSCRIÇÕES
    erros, larguras = [], []
    print(f"-> A converter as imagens para tons de cinzento com {args.altura}px de altura...")
    conjuntos = {
        "train": preparar("train", True, args, erros, larguras),   ## com as variações
        "val": preparar("val", False, args, erros, larguras),      ## só originais
        "test": preparar("test", False, args, erros, larguras),    ## só originais
    }

    ## imagens de linhas que já não estão em nenhum conjunto (ex: página que deixou de alinhar)
    validos = {i for v in conjuntos.values() for i, _ in v}
    antigas = [f for f in os.listdir(IMAGENS) if os.path.splitext(f)[0] not in validos]
    for f in antigas:
        os.remove(os.path.join(IMAGENS, f))

    ## 3. VALIDAÇÃO E TESTE SÓ COM ORIGINAIS (as variações têm "_1_1", "_2_2", ... no nome)
    for nome in ("val", "test"):
        aumentadas = [i for i, _ in conjuntos[nome] if re.match(r"p\d+_\d_\d_", i)]
        if aumentadas:
            raise SystemExit(f"❌ '{nome}' tem imagens aumentadas: {aumentadas[:3]}")

    ## 4. SÍMBOLOS: de todos os conjuntos (um símbolo que falte no syms faz o PyLaia falhar),
    ##    mas avisa dos que nunca aparecem no treino (o modelo não os vai conseguir prever)
    contagem = {k: Counter(c for _, t in v for c in t) for k, v in conjuntos.items()}
    todos = set().union(*contagem.values()) - {" "}
    so_fora_treino = sorted(todos - set(contagem["train"]))

    with open(os.path.join(PYLAIA_DATA, "syms.txt"), "w", encoding="utf-8", newline="\n") as fp:
        fp.write(f"{CTC} 0\n{ESPACO} 1\n")  ## o CTC (blank) tem de ser o índice 0
        for i, c in enumerate(sorted(todos), start=2):
            fp.write(f"{c} {i}\n")

    ## 5. TABELAS
    for nome, itens in conjuntos.items():
        escrever_tabela(os.path.join(PYLAIA_DATA, f"{nome}.txt"), itens)
        if nome != "train":
            with open(os.path.join(PYLAIA_DATA, f"{nome}_ids.txt"), "w", encoding="utf-8", newline="\n") as fp:
                fp.writelines(i + "\n" for i, _ in itens)

    info = {"altura": args.altura, "img_dirs": IMAGENS, "n_simbolos": len(todos) + 2,
            "linhas": {k: len(v) for k, v in conjuntos.items()},
            "paginas": {k: sorted(v, key=int) for k, v in pags.items()}}
    with open(info_path, "w", encoding="utf-8") as fp:
        json.dump(info, fp, ensure_ascii=False, indent=1)

    ## RESUMO
    print(f"-> Dados do PyLaia em {PYLAIA_DATA}")
    for nome, itens in conjuntos.items():
        print(f"   {nome:<5}: {len(itens):>5} linhas  ({len(pags[nome])} páginas)")
    print(f"   syms : {len(todos) + 2} símbolos (com {CTC} e {ESPACO})")
    if larguras:
        larguras.sort()
        print(f"   imagens: {len(validos)} em images/ ({args.altura}px de altura, largura "
              f"mín {larguras[0]} / mediana {larguras[len(larguras) // 2]} / máx {larguras[-1]} px)")
    if antigas:
        print(f"   ({len(antigas)} imagens antigas apagadas de images/)")
    if so_fora_treino:
        print(f"⚠️ Símbolos que só aparecem em val/test (o modelo nunca os vê no treino): {so_fora_treino}")
    if erros:
        print(f"⚠️ {len(erros)} linhas ignoradas:")
        for e in erros[:20]:
            print("   ", e)
    if conjuntos["train"]:
        i, t = conjuntos["train"][0]
        print(f"\nExemplo de linha do train.txt:\n   {i} {' '.join(simbolos(t))[:120]}")
    print(f"\nNo PyLaia usa:  img_dirs = {IMAGENS}   e   --fixed_input_height {args.altura}")
