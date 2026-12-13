# Segmenta cada página em linhas (Kraken) e associa cada recorte ao texto da label.
# Usa tanto o CORPO como as NOTAS DE MARGEM (esquerda e/ou direita) para treino.
#
# Uso (env arquivoia, na pasta research/):
#   python pipeline/segmentation.py              (usa a cache do Kraken se existir)
#   python pipeline/segmentation.py --refazer    (volta a segmentar todas as páginas)
#   python pipeline/segmentation.py --sem-mascara  (recortes retangulares, como antes)
#   python pipeline/segmentation.py --sem-regras   (não usa as linhas verticais do papel)
#   python pipeline/segmentation.py --debug 83 88  (desenha as caixas dessas páginas em data/seg_debug/)
#
# Correções (dez/2026), vistas nas páginas p88 e p83 do teste:
# - REGRAS VERTICAIS: muitos livros têm uma linha traçada a separar a coluna da margem do corpo.
#   O Kraken junta a nota de margem e a linha do corpo ao lado numa só linha, e o recorte levava
#   a margem e cortava o fim da linha. Agora as linhas verticais do papel são detetadas com
#   OpenCV e as linhas do Kraken que as atravessam são divididas aí.
# - PÁGINAS DE DUAS METADES (p57, p88): a coluna do corpo é calculada à altura de cada linha
#   (linhas vizinhas) e cada regra vertical só vale na faixa vertical onde foi detetada.
# - MÁSCARA: o recorte já não é o retângulo da linha. O que fica fora do contorno (polígono)
#   que o Kraken dá para a linha é pintado com a cor do papel, para tirar as hastes e pernas
#   das letras das linhas de cima e de baixo (letra inclinada e linhas juntas, como na p83).
import os, re, sys, json, time, argparse
import statistics as st
from PIL import Image, ImageDraw, ImageFilter, ImageStat

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.paths import IMGS, LABELS, DATA, LINHAS as OUT, CSV, LINHAS_JSON, SEG_CACHE as CACHE

DEBUG = os.path.join(DATA, "seg_debug")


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

class Caixa(tuple):
    """(x0, y0, x1, y1) + os polígonos do Kraken das linhas que a formam (para a máscara).
    Comporta-se como um tuplo normal: o resto do código não precisa de saber dos polígonos."""
    def __new__(cls, c, polis=()):
        o = super().__new__(cls, tuple(float(v) for v in c[:4]))
        o.polis = tuple(polis)
        return o


polis = lambda c: getattr(c, "polis", ())


def bbox(poly):
    xs, ys = zip(*poly)
    return (min(xs), min(ys), max(xs), max(ys))


cx = lambda c: (c[0] + c[2]) / 2
cy = lambda c: (c[1] + c[3]) / 2
alt = lambda c: c[3] - c[1]
larg = lambda c: c[2] - c[0]


def uniao(cs):
    return Caixa((min(c[0] for c in cs), min(c[1] for c in cs),
                  max(c[2] for c in cs), max(c[3] for c in cs)),
                 [p for c in cs for p in polis(c)])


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


def coluna_local(caixas, k=9):
    """Função c -> (x0, x1, tol) da coluna do corpo à ALTURA da caixa c: mediana das k linhas
    largas mais próximas na vertical. Há páginas feitas de duas metades coladas (p57, p88) em
    que a coluna está noutra posição em cada metade: com a coluna da página inteira, as linhas
    de uma das metades perdiam o início ou o fim."""
    lmax = max(larg(c) for c in caixas)
    largas = [c for c in caixas if larg(c) > 0.5 * lmax]
    def col(c):
        viz = sorted(largas, key=lambda o: abs(cy(o) - cy(c)))[:k]
        x0 = st.median(o[0] for o in viz)
        x1 = st.median(o[2] for o in viz)
        return x0, x1, 0.05 * (x1 - x0)
    return col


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
        out += [Caixa((c[0], c[1] + j * passo, c[2], c[1] + (j + 1) * passo), polis(c)) for j in range(k)]
    return out


## ---------------------------------------------------------------- REGRAS VERTICAIS DO PAPEL

class Regra(float):
    """Posição x de uma linha vertical do papel (comporta-se como um número) + a faixa vertical
    (y0, y1) onde ela existe. Numa página de duas metades coladas a regra de uma metade não
    vale para a outra."""
    def __new__(cls, x, y0=float("-inf"), y1=float("inf")):
        o = super().__new__(cls, x)
        o.y0, o.y1 = y0, y1
        return o


def cobre(r, c):
    """A regra r existe à altura da caixa c (mais de metade da altura da caixa)?"""
    y0, y1 = getattr(r, "y0", float("-inf")), getattr(r, "y1", float("inf"))
    return min(c[3], y1) - max(c[1], y0) > 0.5 * alt(c)


def regras_verticais(caminho):
    """Posições x das linhas verticais traçadas no papel (ex: a que separa a coluna da margem).
    Uma linha manuscrita nunca é tão comprida e direita: só contam traços verticais finos com
    mais de 1/4 da altura da página."""
    import cv2  ## opencv (env arquivoia)
    import numpy as np
    g = cv2.imdecode(np.fromfile(caminho, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)  ## aceita acentos no caminho
    if g is None:
        return []
    H, W = g.shape
    bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 12)
    ## só ficam os traços verticais com pelo menos H/12 seguidos
    vert = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, H // 12))))
    ## fechar pequenas falhas da linha (tinta fraca) antes de medir o comprimento
    vert = cv2.morphologyEx(vert, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, max(15, H // 20))))
    n, _, stats, _ = cv2.connectedComponentsWithStats(vert)
    segs = []
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        meio = x + w / 2
        if h > 0.25 * H and w < 0.02 * W and 0.03 * W < meio < 0.97 * W:
            segs.append((meio, y, y + h))
    ## juntar deteções da mesma linha (duas partes, ou uma linha dupla): x médio, faixa unida
    out = []
    for x, y0, y1 in sorted(segs):
        if out and x - out[-1][0] < 0.015 * W:
            px, py0, py1 = out[-1]
            out[-1] = ((px + x) / 2, min(py0, y0), max(py1, y1))
        else:
            out.append((x, y0, y1))
    ## a faixa é alargada um pouco: a tinta da regra falha muitas vezes nas pontas
    return [Regra(x, y0 - 0.03 * H, y1 + 0.03 * H) for x, y0, y1 in out]


def filtrar_regras(caixas, regras):
    """Só servem as regras na zona das margens: no terço esquerdo ou direito do texto.
    Um vinco ou dobra vertical no meio do corpo não pode partir as linhas ao meio."""
    if not caixas or not regras:
        return []
    a, b = min(c[0] for c in caixas), max(c[2] for c in caixas)
    return [x for x in regras if x < a + 0.35 * (b - a) or x > b - 0.35 * (b - a)]


def dividir_nas_regras(caixas, regras):
    """Divide as caixas que atravessam uma regra vertical: a nota de margem fica de um lado e
    a linha do corpo do outro. Um bocadinho que só passa a regra (a própria tinta da regra ou
    o fim de uma letra) é cortado em vez de virar uma caixa nova."""
    if not regras or not caixas:
        return caixas, 0
    h = st.median(alt(c) for c in caixas)
    folga = max(2, 0.1 * h)
    out, divididas = [], 0
    for c in caixas:
        partes = [c]
        for x in regras:
            if not cobre(x, c):  ## a regra não existe à altura desta linha
                continue
            novas = []
            for p in partes:
                esq, dir_ = x - p[0], p[2] - x
                if esq <= folga or dir_ <= folga:  ## não atravessa
                    novas.append(p)
                elif esq > h and dir_ > h:          ## texto dos dois lados: divide
                    novas += [Caixa((p[0], p[1], x - folga, p[3]), polis(p)),
                              Caixa((x + folga, p[1], p[2], p[3]), polis(p))]
                    divididas += 1
                elif esq > dir_:                    ## só passa um bocadinho para a direita
                    novas.append(Caixa((p[0], p[1], x - folga, p[3]), polis(p)))
                else:                               ## só passa um bocadinho para a esquerda
                    novas.append(Caixa((x + folga, p[1], p[2], p[3]), polis(p)))
            partes = novas
        out += partes
    return out, divididas


def juntar_por_zona(caixas, regras):
    """Entre duas regras verticais tudo pertence à mesma coluna: junta os fragmentos de cada
    linha ANTES de calcular a coluna do corpo (o Kraken às vezes parte uma linha em dois e a
    metade da direita era tomada por margem direita, cortando o fim da linha)."""
    if not regras:
        return caixas
    ## zona de uma caixa = as regras (que existem à altura dela) que ficam à sua esquerda
    zonas = {}
    for c in caixas:
        z = tuple(sorted(float(x) for x in regras if x <= cx(c) and cobre(x, c)))
        zonas.setdefault(z, []).append(c)
    out = []
    for cs in zonas.values():
        out += juntar_mesma_linha(cs)
    return out


## ---------------------------------------------------------------- COLUNAS E ALINHAMENTO

def separar_colunas(caixas, regras=()):
    """Divide as caixas de uma página em (corpo, margem_esq, margem_dir, cortar).
    `cortar(c)` limita um recorte do corpo à coluna, para não levar a nota de margem."""
    caixas, _ = dividir_nas_regras(caixas, regras)
    caixas = limpar_ruido(caixas)
    caixas = juntar_por_zona(caixas, regras)
    if not caixas:
        return [], [], [], lambda c: c
    col = coluna_local(caixas)

    def lado(c):
        x0, x1, tol = col(c)
        return "esq" if cx(c) < x0 - tol else "dir" if cx(c) > x1 + tol else "corpo"

    corpo = dividir_altas(juntar_mesma_linha([c for c in caixas if lado(c) == "corpo"]))
    esq = juntar_mesma_linha([c for c in caixas if lado(c) == "esq"])
    dir_ = juntar_mesma_linha([c for c in caixas if lado(c) == "dir"])

    gx0, gx1, gtol = coluna_corpo(caixas)

    def cortar(c):
        """Limita o recorte do corpo à coluna com a folga, mas nunca para lá de uma regra
        vertical que exista à altura da linha. A coluna é a MAIS LARGA entre a da página e a
        local: a local, sozinha, cortava linhas compridas no meio de linhas curtas (fim de
        parágrafo); a da página, sozinha, cortava as linhas da metade mais larga (p88)."""
        x0, x1, tol = col(c)
        rs = [x for x in regras if cobre(x, c)]
        lim0 = max([min(x0 - tol, gx0 - gtol)] + [x for x in rs if x0 - tol < x <= x0 + tol])
        lim1 = min([max(x1 + tol, gx1 + gtol)] + [x for x in rs if x1 - tol <= x < x1 + tol])
        return Caixa((max(c[0], lim0), c[1], min(c[2], lim1), c[3]), polis(c))

    return corpo, esq, dir_, cortar


def alinhar(caixas, corpo, esq, dir_, regras=()):
    """Emparelha as caixas do Kraken com o texto da label.
    Devolve (pares, problema, avisos), com pares = [(caixa, texto, tipo, i)].
    Se o corpo não alinhar, pares = [] e `problema` diz porquê."""
    corpo_cx, esq_cx, dir_cx, cortar = separar_colunas(caixas, regras)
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


## ---------------------------------------------------------------- RECORTES

def cor_do_papel(img):
    """Cor mediana da página (o fundo, porque a tinta é uma pequena parte)."""
    return tuple(int(v) for v in ImageStat.Stat(img).median)


def recortar(img, caixa, fundo, mascara=True):
    """Recorta a caixa. Com máscara, o que está fora dos polígonos do Kraken (alargados um
    pouco, para não comer letras) fica com a cor do papel."""
    x0, y0, x1, y1 = (round(v) for v in caixa)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(img.width, max(x1, x0 + 1)), min(img.height, max(y1, y0 + 1))
    rec = img.crop((x0, y0, x1, y1))
    if not mascara or not polis(caixa):
        return rec
    m = Image.new("L", rec.size, 0)
    d = ImageDraw.Draw(m)
    for p in polis(caixa):
        if len(p) >= 3:
            d.polygon([(x - x0, y - y0) for x, y in p], fill=255)
    pad = max(1, round(0.08 * (y1 - y0)))
    m = m.filter(ImageFilter.MaxFilter(2 * pad + 1))
    if m.getbbox() is None:  ## polígono fora da caixa: fica o retângulo
        return rec
    return Image.composite(rec, Image.new(rec.mode, rec.size, fundo), m)


def desenhar_debug(img, pares, regras, caminho):
    """Página com as regras verticais (azul) e os recortes (verde corpo, laranja margem)."""
    os.makedirs(DEBUG, exist_ok=True)
    im = img.copy()
    d = ImageDraw.Draw(im)
    for x in regras:
        y0, y1 = max(0, getattr(x, "y0", 0)), min(im.height, getattr(x, "y1", im.height))
        d.line([(x, y0), (x, y1)], fill=(0, 90, 255), width=3)
    for caixa, texto, tipo, i in pares:
        cor = (0, 170, 0) if tipo == "corpo" else (255, 120, 0)
        for p in polis(caixa):
            d.line([tuple(v) for v in p] + [tuple(p[0])], fill=(200, 0, 200), width=1)
        d.rectangle([round(v) for v in caixa], outline=cor, width=2)
        d.text((caixa[0] + 3, caixa[1] + 1), f"{tipo[0]}{i}", fill=cor)
    im.save(caminho)


## ---------------------------------------------------------------- KRAKEN (com cache)

def caixas_kraken(f, refazer=False):
    """Caixas das linhas que o Kraken deteta na imagem `f`, com o polígono de cada linha.
    A cache antiga (só retângulos) continua a funcionar, mas sem máscara: usa --refazer."""
    cache = os.path.join(CACHE, f.rsplit(".", 1)[0] + ".json")
    if not refazer and os.path.exists(cache):
        with open(cache) as fp:
            dados = json.load(fp)
        if isinstance(dados, dict):
            return [Caixa(l["caixa"], [l["poligono"]]) for l in dados["linhas"]], True
        return [Caixa(c) for c in dados], False  ## formato antigo
    from pipeline.kraken_compat import segmentar  # só carrega o Kraken se for mesmo preciso
    seg = segmentar(Image.open(os.path.join(IMGS, f)).convert("RGB"))
    linhas = [{"caixa": list(bbox(l.boundary)), "poligono": [list(map(float, p)) for p in l.boundary]}
              for l in seg.lines]
    with open(cache, "w") as fp:
        json.dump({"linhas": linhas}, fp)
    return [Caixa(l["caixa"], [l["poligono"]]) for l in linhas], True


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Segmenta as páginas em linhas e associa o texto das labels.")
    ap.add_argument("--refazer", action="store_true", help="volta a correr o Kraken em todas as páginas")
    ap.add_argument("--sem-mascara", action="store_true", help="recortes retangulares (sem máscara do polígono)")
    ap.add_argument("--sem-regras", action="store_true", help="não deteta as linhas verticais do papel")
    ap.add_argument("--debug", nargs="*", default=None, metavar="PAG",
                    help="desenha as caixas em data/seg_debug/ (sem números = todas as páginas)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  ## consola do Windows
    mascara = not args.sem_mascara
    if not args.sem_regras:
        ## no Windows, o OpenCV tem de ser carregado ANTES do Kraken/torch: ao contrário dá
        ## "ImportError: DLL load failed while importing cv2" (conflito de DLLs)
        import cv2  # noqa: F401

    os.makedirs(OUT, exist_ok=True)
    os.makedirs(CSV, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)

    ## recortes antigos saem, para não ficarem ficheiros de páginas que agora falham
    for velho in os.listdir(OUT):
        if velho.endswith(".png"):
            os.remove(os.path.join(OUT, velho))

    manifesto, falhas, avisos = [], [], []
    com_regras, sem_poligonos = [], 0
    originais = sorted([f for f in os.listdir(IMGS) if re.fullmatch(r"image_\d+\.jpg", f)],
                       key=lambda x: int(re.findall(r"\d+", x)[0]))
    total = len(originais)
    print(f"{total} páginas para segmentar  (máscara: {'sim' if mascara else 'não'}, "
          f"regras verticais: {'não' if args.sem_regras else 'sim'})", flush=True)
    t_inicio = time.time()

    for idx, f in enumerate(originais, 1):
        n = re.findall(r"\d+", f)[0]
        t0 = time.time()
        print(f"[{idx}/{total}] {f}:", end=" ", flush=True)
        corpo, esq, dir_ = ler_label(os.path.join(LABELS, f"label_{n}.txt"))
        caixas, tem_poligonos = caixas_kraken(f, args.refazer)
        sem_poligonos += not tem_poligonos
        regras = [] if args.sem_regras else filtrar_regras(caixas, regras_verticais(os.path.join(IMGS, f)))
        _, n_div = dividir_nas_regras(limpar_ruido(caixas), regras)
        if regras and n_div:
            com_regras.append((n, len(regras), n_div))
        else:
            regras = []  ## regra que nenhuma linha atravessa não muda nada
        pares, problema, av = alinhar(caixas, corpo, esq, dir_, regras)
        avisos += [(f, a) for a in av]

        if args.debug is not None and (not args.debug or n in args.debug):
            desenhar_debug(Image.open(os.path.join(IMGS, f)).convert("RGB"), pares, regras,
                           os.path.join(DEBUG, f"p{n}.jpg"))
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
            fundo = cor_do_papel(img)
            for caixa, texto, tipo, i in pares:
                nome = f"p{n}{var}_{tipo}_l{i:02d}.png"
                recortar(img, caixa, fundo, mascara).save(os.path.join(OUT, nome))
                manifesto.append({"pagina": n, "variante": var, "ficheiro": nome, "texto": texto,
                                  "tipo": "corpo" if tipo == "corpo" else "margem", "linha": i})

        n_c = sum(p[2] == "corpo" for p in pares)
        extra = f", regra vertical: {n_div} linhas divididas" if regras else ""
        print(f"ok: {n_c} corpo + {len(pares) - n_c} margem{extra} ({time.time() - t0:.1f}s)", flush=True)

    print(f"\nconcluído em {(time.time() - t_inicio) / 60:.1f} min", flush=True)
    with open(LINHAS_JSON, "w", encoding="utf-8") as fp:
        json.dump(manifesto, fp, ensure_ascii=False, indent=1)

    originais_m = [m for m in manifesto if m["variante"] == ""]
    n_corpo = sum(m["tipo"] == "corpo" for m in originais_m)
    paginas = len({m["pagina"] for m in originais_m})
    print(f"{paginas}/{total} páginas alinhadas: {n_corpo} linhas de corpo + "
          f"{len(originais_m) - n_corpo} notas de margem ({len(manifesto)} recortes com as variações)")
    if com_regras:
        print(f"páginas com regra vertical usada ({len(com_regras)}): "
              + ", ".join(f"p{n} ({d} linhas divididas)" for n, _, d in com_regras))
    if mascara and sem_poligonos:
        print(f"⚠️ {sem_poligonos} páginas com a cache antiga (sem polígonos): recortes sem máscara. "
              f"Corre com --refazer.")
    print(f"páginas não alinhadas ({len(falhas)}):")
    for x in falhas: print("  ", *x)
    print(f"margens ignoradas ({len(avisos)}):")
    for x in avisos: print("  ", *x)
    if args.debug is not None:
        print(f"-> imagens de verificação em {DEBUG}")
    print("\n-> corre agora o pipeline/split.py para atualizar o split.json")
