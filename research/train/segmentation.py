# Segmenta cada página em linhas (Kraken) e associa cada recorte ao texto da label.
# Usa tanto o CORPO como as NOTAS DE MARGEM para treino.
import os, re, json, time
from PIL import Image
from kraken_compat import segmentar  # Kraken que também funciona no Windows

## caminhos a partir da pasta research/ (funciona em Windows/Mac/Linux e de qualquer pasta)
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMGS = os.path.join(RAIZ, "data", "dataset_processed", "images")
LABELS = os.path.join(RAIZ, "data", "dataset_processed", "labels")
OUT = os.path.join(RAIZ, "data", "linhas")
CSV = os.path.join(RAIZ, "data", "csv")
os.makedirs(OUT, exist_ok=True)
os.makedirs(CSV, exist_ok=True)

## SEPARADOR ENTRE MARGEM E CORPO NAS LABELS: tab ou 3+ espaços (espaçamento de alinhamento)
SEP = re.compile(r"\t| {3,}")


def ler_label(path):
    """Lê uma label e devolve (corpo, margem, lado).
    corpo[i] e margem[i] são o texto da linha i; margem[i] == "" se não houver nota.
    lado é "esquerda" ou "direita" (onde estão as notas de margem nesta página)."""
    linhas = []
    ## utf-8-sig ignora o BOM que o Bloco de Notas do Windows às vezes põe; rstrip tira \n e \r\n
    with open(path, encoding="utf-8-sig") as fp:
        for l in fp:
            campos = [c.strip() for c in SEP.split(l.rstrip("\r\n")) if c.strip()]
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

    originais = sorted(originais, key=lambda x: int(re.findall(r"\d+", x)[0]))
    total = len(originais)
    print(f"{total} páginas para segmentar", flush=True)
    t_inicio = time.time()

    for idx, f in enumerate(originais, 1):
        n = re.findall(r"\d+", f)[0]
        t0 = time.time()
        print(f"[{idx}/{total}] {f}: a segmentar...", end=" ", flush=True)
        corpo, margem, lado = ler_label(os.path.join(LABELS, f"label_{n}.txt"))

        seg = segmentar(Image.open(os.path.join(IMGS, f)).convert("RGB"))
        caixas = [bbox(l.boundary) for l in seg.lines]
        if not caixas:
            falhas.append((f, "sem linhas detetadas"))
            print("FALHA: sem linhas detetadas", flush=True)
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
            print(f"FALHA: {len(corpo_cx)} linhas detetadas vs {len(corpo)} na label ({time.time() - t0:.1f}s)", flush=True)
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

        print(f"ok: {len(corpo_cx)} corpo + {len(por_linha)} margem ({time.time() - t0:.1f}s)", flush=True)

    print(f"\nconcluído em {(time.time() - t_inicio) / 60:.1f} min", flush=True)
    with open(os.path.join(CSV, "linhas.json"), "w", encoding="utf-8") as fp:
        json.dump(manifesto, fp, ensure_ascii=False, indent=1)

    n_corpo = sum(m["tipo"] == "corpo" and m["variante"] == "" for m in manifesto)
    n_margem = sum(m["tipo"] == "margem" and m["variante"] == "" for m in manifesto)
    print(f"{len(manifesto)} recortes ({n_corpo} linhas de corpo + {n_margem} notas de margem, sem contar variações)")
    print(f"páginas não alinhadas ({len(falhas)}):")
    for x in falhas: print("  ", x)
    print(f"avisos de margem ({len(avisos)}):")
    for x in avisos: print("  ", x)
