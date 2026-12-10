# Divide as PÁGINAS alinhadas (as que estão no linhas.json) em treino / validação / teste.
# A divisão é por página (nunca há linhas da mesma página em dois conjuntos) e ESTRATIFICADA
# por registo (podentes-1910, saojose-lisboa-1895, ...): cada livro tem letra e papel diferentes,
# por isso a validação e o teste devem ter páginas de todos.
#
# O split.json é a fonte ÚNICA para o TrOCR e o PyLaia: os dois são testados nas mesmas páginas.
# Uso (na pasta research/):  python pipeline/split.py
import os, sys, json, random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.paths import DATASET, CSV, LINHAS_JSON, SPLIT_JSON, ler_json

TIPOS = ["Batismos", "Casamentos", "Obitos"]  ## a mesma ordem do limpeza_dados.py
EXT = (".jpg", ".jpeg", ".png")
VAL, TESTE = 0.1, 0.1


def registo_de_cada_pagina():
    """Reconstrói a numeração do limpeza_dados.py (image_1, image_2, ... por tipo e registo, por
    ordem alfabética) e devolve {"1": "Batismos/podentes-1910", ...}."""
    paginas, n = {}, 1
    for tipo in TIPOS:
        pasta = os.path.join(DATASET, tipo)
        if not os.path.isdir(pasta):
            continue
        for registo in sorted(os.listdir(pasta)):
            imgs = os.path.join(pasta, registo, "images")
            if not os.path.isdir(imgs):
                continue
            for f in sorted(os.listdir(imgs)):
                if f.lower().endswith(EXT):
                    paginas[str(n)] = f"{tipo}/{registo}"
                    n += 1
    return paginas


if __name__ == "__main__":
    linhas = ler_json(LINHAS_JSON)
    disponiveis = sorted({str(l["pagina"]) for l in linhas}, key=int)
    print(f"-> {len(disponiveis)} páginas alinhadas no linhas.json")

    registo = registo_de_cada_pagina()
    if not all(p in registo for p in disponiveis):
        print("   (aviso: não consegui ligar as páginas aos registos em dataset/; split sem estratificar)")
        registo = {p: "todos" for p in disponiveis}

    grupos = {}
    for p in disponiveis:
        grupos.setdefault(registo[p], []).append(p)

    random.seed(42)
    split = {"train": [], "val": [], "test": []}
    for nome, pags in grupos.items():
        random.shuffle(pags)
        ## pelo menos 1 página de val e 1 de teste por registo, se houver páginas suficientes
        n_val = max(1, round(len(pags) * VAL)) if len(pags) >= 3 else 0
        n_test = max(1, round(len(pags) * TESTE)) if len(pags) >= 3 else 0
        split["test"] += pags[:n_test]
        split["val"] += pags[n_test:n_test + n_val]
        split["train"] += pags[n_test + n_val:]
        print(f"   {nome:<32} {len(pags):>2} páginas -> train {len(pags) - n_val - n_test}, val {n_val}, test {n_test}")

    split = {k: sorted(v, key=int) for k, v in split.items()}
    os.makedirs(CSV, exist_ok=True)
    with open(SPLIT_JSON, "w", encoding="utf-8") as fp:
        json.dump(split, fp, indent=2)

    ## nº de linhas (originais, sem as variações) em cada conjunto
    for k, v in split.items():
        n = sum(1 for l in linhas if str(l["pagina"]) in v and l.get("variante", "") == "")
        print(f"-> {k:<5}: {len(v):>2} páginas, {n:>4} linhas  {v}")
    print("-> split.json atualizado")
