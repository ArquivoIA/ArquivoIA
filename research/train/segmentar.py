# Segmenta cada página em linhas (Kraken) e associa cada recorte ao texto da label.
# Usa tanto o CORPO como as NOTAS DE MARGEM para treino.
import os, re, json
from PIL import Image
from kraken import blla

IMGS, LABELS, OUT = "../data/dataset_processed/images", "../data/dataset_processed/labels", "../data/linhas"
os.makedirs(OUT, exist_ok=True)

## SEPARADOR ENTRE MARGEM E CORPO NAS LABELS: tab ou 3+ espaços (espaçamento de alinhamento)
SEP = re.compile(r"\t| {3,}")


def ler_label(path):
    """Lê uma label e devolve (corpo, margem, lado).
    corpo[i] e margem[i] são o texto da linha i; margem[i] == "" se não houver nota.
    lado é "esquerda" ou "direita" (onde estão as notas de margem nesta página)."""
    linhas = []
    for l in open(path, encoding="utf-8"):
        campos = [c.strip() for c in SEP.split(l.rstrip("\n")) if c.strip()]
        if campos:
            linhas.append(campos)

    ## de que lado está a margem? (a nota de margem é o campo mais curto)
    duplas = [c for c in linhas if len(c) >= 2]
    esquerda = sum(len(c[0]) < len(c[-1]) for c in duplas) > len(duplas) / 2

    corpo, margem = [], []
    for c in linhas:
        if len(c) == 1:
            corpo.append(c[0]); margem.append("")
        elif esquerda:
            margem.append(c[0]); corpo.append(" ".join(c[1:]))
        else:
            corpo.append(" ".join(c[:-1])); margem.append(c[-1])
    return corpo, margem, "esquerda" if esquerda else "direita"


def bbox(poly):
    xs, ys = zip(*poly)
    return (min(xs), min(ys), max(xs), max(ys))


cx = lambda c: (c[0] + c[2]) / 2
cy = lambda c: (c[1] + c[3]) / 2
uniao = lambda cs: (min(c[0] for c in cs), min(c[1] for c in cs),
                    max(c[2] for c in cs), max(c[3] for c in cs))


if __name__ == "__main__":
    manifesto, falhas, avisos = [], [], []
    originais = [f for f in os.listdir(IMGS) if re.fullmatch(r"image_\d+\.jpg", f)]

    for f in sorted(originais, key=lambda x: int(re.findall(r"\d+", x)[0])):
        n = re.findall(r"\d+", f)[0]
        corpo, margem, lado = ler_label(os.path.join(LABELS, f"label_{n}.txt"))

        seg = blla.segment(Image.open(os.path.join(IMGS, f)).convert("RGB"))
        caixas = [bbox(l.boundary) for l in seg.lines]
        if not caixas:
            falhas.append((f, "sem linhas detetadas"))
            continue

        ## A COLUNA DO CORPO é definida pelas linhas largas
        larg_max = max(c[2] - c[0] for c in caixas)
        largas = [c for c in caixas if c[2] - c[0] > 0.5 * larg_max]
        x0, x1 = min(c[0] for c in largas), max(c[2] for c in largas)

        ## corpo = centro dentro da coluna (apanha também as últimas linhas curtas)
        corpo_cx = sorted([c for c in caixas if x0 <= cx(c) <= x1], key=cy)
        ## margem = centro fora da coluna, do lado certo
        margem_cx = [c for c in caixas if (cx(c) < x0 if lado == "esquerda" else cx(c) > x1)]

        if len(corpo_cx) != len(corpo):
            falhas.append((f, "corpo", len(corpo_cx), len(corpo)))
            continue

        pares = [(c, corpo[i], "corpo", i) for i, c in enumerate(corpo_cx)]

        ## ASSOCIAR cada recorte de margem à linha do corpo mais próxima em altura
        por_linha = {}
        for c in margem_cx:
            i = min(range(len(corpo_cx)), key=lambda k: abs(cy(corpo_cx[k]) - cy(c)))
            por_linha.setdefault(i, []).append(c)

        for i, cs in por_linha.items():
            if margem[i]:
                pares.append((uniao(cs), margem[i], "margem", i))
            else:
                avisos.append((f, i, "caixa de margem sem texto"))
        for i, t in enumerate(margem):
            if t and i not in por_linha:
                avisos.append((f, i, f"texto de margem sem caixa: {t}"))

        ## as variações da augmentation têm a mesma geometria -> reutilizar as caixas
        for var in ["", "_1_1", "_1_2", "_2_1", "_2_2"]:
            caminho = os.path.join(IMGS, f"image_{n}{var}.jpg")
            if not os.path.exists(caminho):
                continue
            img = Image.open(caminho).convert("RGB")
            for caixa, texto, tipo, i in pares:
                nome = f"p{n}{var}_{tipo}_l{i:02d}.png"
                img.crop(caixa).save(os.path.join(OUT, nome))
                manifesto.append({"pagina": n, "variante": var, "ficheiro": nome,
                                  "texto": texto, "tipo": tipo, "linha": i})

    json.dump(manifesto, open("../data/csv/linhas.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    n_corpo = sum(m["tipo"] == "corpo" and m["variante"] == "" for m in manifesto)
    n_margem = sum(m["tipo"] == "margem" and m["variante"] == "" for m in manifesto)
    print(f"{len(manifesto)} recortes ({n_corpo} linhas de corpo + {n_margem} notas de margem, sem contar variações)")
    print(f"páginas não alinhadas ({len(falhas)}):")
    for x in falhas: print("  ", x)
    print(f"avisos de margem ({len(avisos)}):")
    for x in avisos: print("  ", x)
