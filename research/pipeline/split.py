# Divide as PÁGINAS alinhadas (as que estão no linhas.json) em treino / validação / teste.
# A divisão é por página (nunca há linhas da mesma página em dois conjuntos) e ESTRATIFICADA
# por registo (podentes-1910, saojose-lisboa-1895, ...): cada livro tem letra e papel diferentes,
# por isso a validação e o teste devem ter páginas de todos.
#
# O split.json é a fonte ÚNICA para o TrOCR e o PyLaia: os dois são testados nas mesmas páginas.
#
# O split é ESTÁVEL: se já existe um split.json, cada página fica no conjunto onde estava (os
# modelos já treinados nunca viram as páginas de val/test). Só as páginas novas (que passaram a
# alinhar) são sorteadas, e as que deixaram de alinhar saem. Sem isto, qualquer mudança na
# segmentação baralhava tudo e o teste passava a ter páginas usadas no treino.
#
# Uso (na pasta research/):
#   python pipeline/split.py           (mantém o split.json que existir)
#   python pipeline/split.py --novo    (sorteia tudo de novo: OBRIGA a retreinar os modelos)
import os, sys, json, random, argparse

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
    ap = argparse.ArgumentParser(description="Divide as páginas em train/val/test.")
    ap.add_argument("--novo", action="store_true", help="ignora o split.json atual e sorteia tudo de novo")
    args = ap.parse_args()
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

    ## split anterior: cada página fica onde estava
    antigo = {}
    if os.path.exists(SPLIT_JSON) and not args.novo:
        for k, v in ler_json(SPLIT_JSON).items():
            antigo.update({str(p): k for p in v})
        saem = sorted(set(antigo) - set(disponiveis), key=int)
        print(f"-> a manter o split.json atual ({len(antigo)} páginas)"
              + (f"; deixaram de alinhar e saem: {saem}" if saem else ""))

    random.seed(42)
    split = {"train": [], "val": [], "test": []}
    for nome, pags in grupos.items():
        fixas = [p for p in pags if p in antigo]
        novas = [p for p in pags if p not in antigo]
        for p in fixas:
            split[antigo[p]].append(p)
        random.shuffle(novas)
        ## quotas do registo (pelo menos 1 página de val e 1 de teste, se houver páginas
        ## suficientes); as páginas novas só preenchem o que falta, o resto vai para treino
        n_val = max(1, round(len(pags) * VAL)) if len(pags) >= 3 else 0
        n_test = max(1, round(len(pags) * TESTE)) if len(pags) >= 3 else 0
        n_test = max(0, n_test - sum(antigo[p] == "test" for p in fixas))
        n_val = max(0, n_val - sum(antigo[p] == "val" for p in fixas))
        split["test"] += novas[:n_test]
        split["val"] += novas[n_test:n_test + n_val]
        split["train"] += novas[n_test + n_val:]
        extra = f" ({len(novas)} novas)" if antigo and novas else ""
        print(f"   {nome:<32} {len(pags):>2} páginas{extra}")
    if antigo:
        novas_vt = [p for k in ("val", "test") for p in split[k] if p not in antigo]
        if novas_vt:
            print(f"   ⚠️ páginas novas em val/test {novas_vt}: os modelos já treinados não as viram, "
                  f"está tudo certo (só não compares o CER total com o de antes)")

    split = {k: sorted(v, key=int) for k, v in split.items()}
    os.makedirs(CSV, exist_ok=True)
    with open(SPLIT_JSON, "w", encoding="utf-8") as fp:
        json.dump(split, fp, indent=2)

    ## nº de linhas (originais, sem as variações) em cada conjunto
    for k, v in split.items():
        n = sum(1 for l in linhas if str(l["pagina"]) in v and l.get("variante", "") == "")
        print(f"-> {k:<5}: {len(v):>2} páginas, {n:>4} linhas  {v}")
    print("-> split.json atualizado")
