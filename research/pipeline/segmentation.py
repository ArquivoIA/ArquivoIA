# Segmenta cada página em linhas (Kraken) e associa cada recorte ao texto da label.
# Usa tanto o CORPO como as NOTAS DE MARGEM (esquerda e/ou direita) para treino.
#
# Uso (env arquivoia, na pasta research/):
#   python pipeline/segmentation.py            (usa a cache do Kraken se existir)
#   python pipeline/segmentation.py --refazer  (volta a segmentar todas as páginas)
import os, re, sys, json, time
import statistics as st
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.paths import IMGS, LABELS, LINHAS as OUT, CSV, LINHAS_JSON, SEG_CACHE as CACHE


## ---------------------------------------------------------------- LABELS

def ler_label(path):
    """Lê uma label e devolve (corpo, esquerda, direita): três listas independentes com as
    linhas de texto de cada coluna, de cima para baixo.

    Cada linha da label é "margem_esq <TAB> corpo <TAB> margem_dir". Os campos vazios contam:
    uma linha só com nota de margem ("Silva, na Repar-\\t\\t") NÃO é uma linha do corpo.
    Algumas labels têm tabs a mais antes do corpo ("Nº2\\t\\t\\tAos seis dias...")."""
    rows = []
    ## utf-8-sig ignora o BOM que o Bloco de Notas do Windows às vezes põe
    with open(path, encoding="utf-8-sig") as fp:
        for l in fp:
            l = l.rstrip("\r\n")
            if l.strip():
                rows.append([c.strip() for c in l.split("\t")])

    ## há margem direita se alguma linha tiver corpo E nota à direita em campos seguidos
    tem_direita = any(len(r) > 2 and r[1] and r[2] for r in rows)
    corpo, esq, dir_ = [], [], []
    for r in rows:
        e = r[0]
        if tem_direita:
            c, d = (r[1] if len(r) > 1 else ""), " ".join(x for x in r[2:] if x)
        else:
            c, d = " ".join(x for x in r[1:] if x), ""
        if c: corpo.append(c)
        if e: esq.append(e)
        if d: dir_.append(d)
    return corpo, esq, dir_


## ---------------------------------------------------------------- GEOMETRIA

def bbox(poly):
    xs, ys = zip(*poly)
    return (min(xs), min(ys), max(xs), max(ys))


cx = lambda c: (c[0] + c[2]) / 2
cy = lambda c: (c[1] + c[3]) / 2
alt = lambda c: c[3] - c[1]
larg = lambda c: c[2] - c[0]
uniao = lambda cs: (min(c[0] for c in cs), min(c[1] for c in cs),
                    max(c[2] for c in cs), max(c[3] for c in cs))


def limpar_ruido(caixas):
    """Tira pontos, manchas e traços finos (sublinhados, rasuras entre linhas)."""
    if not caixas:
        return caixas
    h = st.median(alt(c) for c in caixas)
    return [c for c in caixas if larg(c) > 1.5 * h and alt(c) > 0.6 * h]


def coluna_corpo(caixas):
    """(x0, x1, tol) da coluna do corpo: MEDIANA dos limites das linhas largas. Com o mínimo/
    máximo, uma única linha fundida com a margem (ex: assinaturas) alargava a coluna e
    engolia a margem."""
    lmax = max(larg(c) for c in caixas)
    largas = [c for c in caixas if larg(c) > 0.5 * lmax]
    x0 = st.median(c[0] for c in largas)
    x1 = st.median(c[2] for c in largas)
    return x0, x1, 0.05 * (x1 - x0)


def juntar_mesma_linha(caixas):
    """Junta fragmentos lado a lado da mesma linha e descarta manchas dentro da faixa de outra."""
    out = []
    for c in sorted(caixas, key=lambda c: -larg(c)):  ## as maiores primeiro
        for i, o in enumerate(out):
            sob = min(c[3], o[3]) - max(c[1], o[1])
            lado_a_lado = c[0] >= o[2] - 5 or c[2] <= o[0] + 5
            dentro = c[0] >= o[0] - 5 and c[2] <= o[2] + 5
            if lado_a_lado and sob > 0.5 * min(alt(c), alt(o)):
                out[i] = uniao([o, c]); break
            if dentro and sob > 0.8 * alt(c):
                break
        else:
            out.append(c)
    return sorted(out, key=cy)


def dividir_altas(caixas):
    """O Kraken às vezes junta duas linhas numa caixa: divide caixas com ~2x a altura típica."""
    if not caixas:
        return caixas
    h = st.median(alt(c) for c in caixas)
    out = []
    for c in caixas:
        k = round(alt(c) / h) if alt(c) > 1.7 * h else 1
        passo = alt(c) / k
        out += [(c[0], c[1] + j * passo, c[2], c[1] + (j + 1) * passo) for j in range(k)]
    return out


def separar_colunas(caixas):
    """Divide as caixas de uma página em (corpo, margem_esq, margem_dir, cortar).
    `cortar(c)` limita um recorte do corpo à coluna, para não levar a nota de margem."""
    caixas = limpar_ruido(caixas)
    if not caixas:
        return [], [], [], lambda c: c
    x0, x1, tol = coluna_corpo(caixas)
    corpo = dividir_altas(juntar_mesma_linha([c for c in caixas if x0 - tol <= cx(c) <= x1 + tol]))
    esq = juntar_mesma_linha([c for c in caixas if cx(c) < x0 - tol])
    dir_ = juntar_mesma_linha([c for c in caixas if cx(c) > x1 + tol])
    cortar = lambda c: (max(c[0], x0 - tol), c[1], min(c[2], x1 + tol), c[3])
    return corpo, esq, dir_, cortar


def alinhar(caixas, corpo, esq, dir_):
    """Emparelha as caixas do Kraken com o texto da label.
    Devolve (pares, problema, avisos), com pares = [(caixa, texto, tipo, i)].
    Se o corpo não alinhar, pares = [] e `problema` diz porquê."""
    corpo_cx, esq_cx, dir_cx, cortar = separar_colunas(caixas)
    if not corpo_cx:
        return [], "sem linhas detetadas", []
    if len(corpo_cx) != len(corpo):
        return [], f"corpo: {len(corpo_cx)} linhas detetadas vs {len(corpo)} na label", []

    pares = [(cortar(c), t, "corpo", i) for i, (c, t) in enumerate(zip(corpo_cx, corpo))]

    ## margens: só entram se o nº de caixas bater certo com o nº de linhas da label
    avisos = []
    for lado, textos, cs in [("esq", esq, esq_cx), ("dir", dir_, dir_cx)]:
        if not textos:
            continue
        if len(cs) == len(textos):
            pares += [(c, t, f"margem_{lado}", i) for i, (c, t) in enumerate(zip(cs, textos))]
        else:
            avisos.append(f"margem {lado} ignorada: {len(cs)} caixas vs {len(textos)} linhas")
    return pares, None, avisos


## ---------------------------------------------------------------- KRAKEN (com cache)

def caixas_kraken(f, refazer=False):
    """Caixas (x0, y0, x1, y1) das linhas que o Kraken deteta na imagem `f`."""
    cache = os.path.join(CACHE, f.rsplit(".", 1)[0] + ".json")
    if not refazer and os.path.exists(cache):
        with open(cache) as fp:
            return [tuple(c) for c in json.load(fp)]
    from pipeline.kraken_compat import segmentar  # só carrega o Kraken se for mesmo preciso
    seg = segmentar(Image.open(os.path.join(IMGS, f)).convert("RGB"))
    caixas = [bbox(l.boundary) for l in seg.lines]
    with open(cache, "w") as fp:
        json.dump(caixas, fp)
    return caixas


if __name__ == "__main__":
    refazer = "--refazer" in sys.argv
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(CSV, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)

    ## recortes antigos saem, para não ficarem ficheiros de páginas que agora falham
    for velho in os.listdir(OUT):
        if velho.endswith(".png"):
            os.remove(os.path.join(OUT, velho))

    manifesto, falhas, avisos = [], [], []
    originais = sorted([f for f in os.listdir(IMGS) if re.fullmatch(r"image_\d+\.jpg", f)],
                       key=lambda x: int(re.findall(r"\d+", x)[0]))
    total = len(originais)
    print(f"{total} páginas para segmentar", flush=True)
    t_inicio = time.time()

    for idx, f in enumerate(originais, 1):
        n = re.findall(r"\d+", f)[0]
        t0 = time.time()
        print(f"[{idx}/{total}] {f}:", end=" ", flush=True)
        corpo, esq, dir_ = ler_label(os.path.join(LABELS, f"label_{n}.txt"))
        pares, problema, av = alinhar(caixas_kraken(f, refazer), corpo, esq, dir_)
        avisos += [(f, a) for a in av]
        if problema:
            falhas.append((f, problema))
            print(f"FALHA: {problema}", flush=True)
            continue

        ## as variações da augmentation têm a mesma geometria -> reutilizar as caixas
        for var in ["", "_1_1", "_1_2", "_2_1", "_2_2"]:
            caminho = os.path.join(IMGS, f"image_{n}{var}.jpg")
            if not os.path.exists(caminho):
                continue
            img = Image.open(caminho).convert("RGB")
            for caixa, texto, tipo, i in pares:
                nome = f"p{n}{var}_{tipo}_l{i:02d}.png"
                img.crop(tuple(round(v) for v in caixa)).save(os.path.join(OUT, nome))
                manifesto.append({"pagina": n, "variante": var, "ficheiro": nome, "texto": texto,
                                  "tipo": "corpo" if tipo == "corpo" else "margem", "linha": i})

        n_c = sum(p[2] == "corpo" for p in pares)
        print(f"ok: {n_c} corpo + {len(pares) - n_c} margem ({time.time() - t0:.1f}s)", flush=True)

    print(f"\nconcluído em {(time.time() - t_inicio) / 60:.1f} min", flush=True)
    with open(LINHAS_JSON, "w", encoding="utf-8") as fp:
        json.dump(manifesto, fp, ensure_ascii=False, indent=1)

    originais_m = [m for m in manifesto if m["variante"] == ""]
    n_corpo = sum(m["tipo"] == "corpo" for m in originais_m)
    paginas = len({m["pagina"] for m in originais_m})
    print(f"{paginas}/{total} páginas alinhadas: {n_corpo} linhas de corpo + "
          f"{len(originais_m) - n_corpo} notas de margem ({len(manifesto)} recortes com as variações)")
    print(f"páginas não alinhadas ({len(falhas)}):")
    for x in falhas: print("  ", *x)
    print(f"margens ignoradas ({len(avisos)}):")
    for x in avisos: print("  ", *x)
    print("\n-> corre agora o pipeline/split.py para atualizar o split.json")
