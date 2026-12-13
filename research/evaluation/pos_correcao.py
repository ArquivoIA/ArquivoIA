# Pós-correção: COMBINA as previsões do TrOCR e do PyLaia e corrige palavras com um léxico.
# Não treina nada: só usa as previsões já guardadas em results/predictions_<modelo>_<conj>.tsv.
#
# Três passos (cada um só fica se melhorar a VALIDAÇÃO):
#   1. ESCOLHA DA LINHA: por omissão fica o TrOCR (é o melhor), mas passa para o PyLaia quando
#      o TrOCR escreve muito mais texto do que o PyLaia (sinal de que inventou, ex: p74_l17
#      "lavrador" -> "e madrinha Anna Maria da Rosa, solteira") ou quando o PyLaia está muito
#      mais confiante.
#   2. FUSÃO DE PALAVRAS: onde os dois modelos leram palavras diferentes, fica a palavra que
#      existe no léxico (ex: TrOCR "Magdolina", PyLaia "Magdalena" -> "Magdalena").
#   3. LÉXICO: uma palavra que não existe no léxico é trocada pela palavra do léxico a 1 letra
#      de distância (a mais frequente), se houver uma só candidata clara. No modo "confirmado"
#      só troca se o PyLaia também leu a palavra sugerida (mais seguro com grafias antigas:
#      sem isto "logar" virava "lugar").
#   Palavras partidas no fim da linha ("Conce-") nunca são mexidas.
#
# O léxico são as palavras das labels de TREINO. Os limiares são escolhidos na VALIDAÇÃO e só
# depois aplicados ao TESTE (o teste nunca é usado para afinar nada). No teste o léxico inclui
# também as labels da validação.
#
# Precisa das previsões dos dois modelos em val E test:
#   python train\trocr\predict.py val                  (env arquivoia)
#   python train\pylaia\predict.py --conjunto val      (env pylaia)
#
# Uso (env arquivoia, na pasta research/):
#   python evaluation/pos_correcao.py
#   python evaluation/avaliar.py trocr pylaia combinado      (compara os três)
#
# Guarda results/predictions_combinado_<val|test>.tsv (o mesmo formato dos modelos, mais a
# coluna "origem") e results/pos_correcao_test.tsv com as linhas que mudaram.
import os, sys, csv, re, json, difflib, argparse, itertools
from collections import Counter
from functools import lru_cache
import jiwer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from pipeline.paths import RESULTS, predictions_path, conjunto
from evaluation.avaliar import normalizar, ler_previsoes

## grelha de limiares experimentada na validação
GRELHA_RAZAO = [1.3, 1.5, 1.8, 2.2, 3.0, None]   ## TrOCR com N vezes o comprimento do PyLaia
GRELHA_CONF = [0.2, 0.3, 0.4, 0.5, None]         ## confiança PyLaia - confiança TrOCR
## léxico: None (não usa) ou (frequência mínima da palavra sugerida, só se o PyLaia confirmar)
GRELHA_LEXICO = [None, (2, True), (5, True), (2, False), (5, False)]
PONTUACAO = ".,;:!?«»\"'()-—=’‘"


## ---------------------------------------------------------------- DADOS

def carregar(nome):
    """Linhas do conjunto com a label e as previsões dos dois modelos."""
    prev = {}
    for m in ("trocr", "pylaia"):
        path = predictions_path(m, nome)
        if not os.path.exists(path):
            cmd = (f"python train\\trocr\\predict.py {nome}" if m == "trocr"
                   else f"python train\\pylaia\\predict.py --conjunto {nome}")
            raise SystemExit(f"❌ falta {path}\n   corre primeiro: {cmd}")
        prev[m] = ler_previsoes(path)
    linhas = []
    for l in conjunto(nome):
        t, p = prev["trocr"].get(l["ficheiro"], {}), prev["pylaia"].get(l["ficheiro"], {})
        linhas.append({"ficheiro": l["ficheiro"], "tipo": l.get("tipo", "corpo"),
                       "texto": normalizar(l["texto"]),
                       "trocr": normalizar(t.get("previsto", "")), "ct": float(t.get("confianca") or 0),
                       "pylaia": normalizar(p.get("previsto", "")), "cp": float(p.get("confianca") or 0)})
    return linhas


def chave(palavra):
    """Forma da palavra usada no léxico: sem pontuação nas pontas e em minúsculas."""
    return palavra.replace("’", "'").replace("‘", "'").strip(PONTUACAO).lower()


def lexico(*conjuntos):
    """Frequência de cada palavra nas labels (só imagens originais)."""
    c = Counter()
    for nome in conjuntos:
        for l in conjunto(nome):
            for w in normalizar(l["texto"]).split():
                k = chave(w)
                if len(k) > 1 and "?" not in k:
                    c[k] += 1
    return c


## ---------------------------------------------------------------- 1. ESCOLHA DA LINHA

def escolher(r, razao, conf):
    """'pylaia' se o TrOCR parece ter inventado texto ou o PyLaia está muito mais confiante."""
    if not r["pylaia"]:
        return "trocr"
    if not r["trocr"]:
        return "pylaia"
    if razao is not None and len(r["trocr"]) > razao * len(r["pylaia"]) + 3:
        return "pylaia"
    if conf is not None and r["cp"] - r["ct"] > conf:
        return "pylaia"
    return "trocr"


## ---------------------------------------------------------------- 2. FUSÃO DE PALAVRAS

def fundir(base, outra, lex):
    """Alinha as palavras das duas leituras. Onde diferem (o mesmo nº de palavras), fica a
    palavra da `outra` se a da `base` não existe no léxico e a da `outra` existe."""
    a, b = base.split(), outra.split()
    sm = difflib.SequenceMatcher(a=[chave(w) for w in a], b=[chave(w) for w in b], autojunk=False)
    out = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "replace" and i2 - i1 == j2 - j1:
            for wa, wb in zip(a[i1:i2], b[j1:j2]):
                ka, kb = chave(wa), chave(wb)
                ## só troca por uma palavra PARECIDA (ex: "batello"->"Castello"); sem isto
                ## "Nº8"->"Nº", "rador"->"ra", "Eduardo"->"dia" (palavras curtas/diferentes do léxico)
                troca = (len(ka) >= 3 and len(kb) >= 3 and ka not in lex and kb in lex
                         and not wa.endswith("-")
                         and difflib.SequenceMatcher(a=ka, b=kb).ratio() >= 0.6)
                out.append(wb if troca else wa)
        else:
            out += a[i1:i2]
    return " ".join(out)


## ---------------------------------------------------------------- 3. LÉXICO

class Corretor:
    """Troca palavras fora do léxico pela palavra do léxico a 1 edição (apagar, trocar, inserir
    ou trocar duas letras seguidas), se houver uma candidata claramente mais frequente."""

    def __init__(self, lex):
        self.lex = lex
        self.letras = sorted({ch for w in lex for ch in w})

    @lru_cache(maxsize=None)
    def sugestao(self, k, freq_min):
        if len(k) < 5 or k in self.lex or not k.isalpha():
            return None
        partes = [(k[:i], k[i:]) for i in range(len(k) + 1)]
        cand = {a + b[1:] for a, b in partes if b}
        cand |= {a + b[1] + b[0] + b[2:] for a, b in partes if len(b) > 1}
        cand |= {a + c + b[1:] for a, b in partes if b for c in self.letras}
        cand |= {a + c + b for a, b in partes for c in self.letras}
        cand = sorted(((self.lex[c], c) for c in cand if c in self.lex), reverse=True)
        if not cand or cand[0][0] < freq_min:
            return None
        if len(cand) > 1 and cand[1][0] * 2 > cand[0][0]:  ## duas candidatas parecidas: não arrisca
            return None
        return cand[0][1]

    def corrigir(self, texto, freq_min, confirmar=None):
        """`confirmar`: conjunto de palavras da outra leitura; a sugestão só entra se lá estiver."""
        out = []
        for w in texto.split():
            k = chave(w)
            s = self.sugestao(k, freq_min) if "[" not in w and not w.endswith("-") else None
            if s and confirmar is not None and s not in confirmar:
                s = None
            if s:
                ini = w[:len(w) - len(w.lstrip(PONTUACAO))]
                fim = w[len(w.rstrip(PONTUACAO)):]
                miolo = w.strip(PONTUACAO)
                if miolo[:1].isupper():
                    s = s[:1].upper() + s[1:]
                w = ini + s + fim
            out.append(w)
        return " ".join(out)


## ---------------------------------------------------------------- COMBINAÇÃO

def combinar(r, cfg, lex, corretor):
    razao, conf, fusao, lexopt = cfg
    origem = escolher(r, razao, conf)
    outra = "pylaia" if origem == "trocr" else "trocr"
    texto = r[origem]
    if fusao and r[outra]:
        texto = fundir(texto, r[outra], lex)
    if lexopt is not None:
        freq, so_confirmado = lexopt
        conf_set = {chave(w) for w in r[outra].split()} if so_confirmado else None
        texto = corretor.corrigir(texto, freq, conf_set)
    return texto, origem


def cer(linhas, textos):
    return jiwer.cer([r["texto"] for r in linhas], [t or " " for t in textos]) if linhas else float("nan")


def aplicar(linhas, cfg, lex, corretor):
    res = [combinar(r, cfg, lex, corretor) for r in linhas]
    return [t for t, _ in res], [o for _, o in res]


def descrever(cfg):
    razao, conf, fusao, lexopt = cfg
    p = []
    p.append(f"PyLaia se TrOCR > {razao}x mais longo" if razao is not None else "")
    p.append(f"PyLaia se conf PyLaia - conf TrOCR > {conf}" if conf is not None else "")
    p.append("fusão de palavras" if fusao else "")
    if lexopt is not None:
        p.append(f"léxico (freq ≥ {lexopt[0]}{', confirmado pelo outro modelo' if lexopt[1] else ''})")
    return "; ".join(x for x in p if x) or "só TrOCR"


def guardar(nome, linhas, textos, origens):
    os.makedirs(RESULTS, exist_ok=True)
    with open(predictions_path("combinado", nome), "w", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp, delimiter="\t")
        w.writerow(["ficheiro", "previsto", "confianca", "origem"])
        for r, t, o in zip(linhas, textos, origens):
            w.writerow([r["ficheiro"], t, f"{r['ct'] if o == 'trocr' else r['cp']:.4f}", o])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Combina TrOCR + PyLaia e corrige com um léxico.")
    ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  ## consola do Windows

    val, test = carregar("val"), carregar("test")
    lex_val = lexico("train")
    lex_test = lexico("train", "val")
    print(f"léxico: {len(lex_val)} palavras (train) | {len(lex_test)} palavras (train+val, para o teste)")
    print(f"val: {len(val)} linhas | test: {len(test)} linhas")

    ## ---- afinar na validação
    corretor_val = Corretor(lex_val)
    configs = list(itertools.product(GRELHA_RAZAO, GRELHA_CONF, [False, True], GRELHA_LEXICO))
    resultados = []
    for cfg in configs:
        textos, _ = aplicar(val, cfg, lex_val, corretor_val)
        resultados.append((cer(val, textos), cfg))
    resultados.sort(key=lambda x: x[0])
    base_val = cer(val, [r["trocr"] for r in val])
    melhor_cer, melhor = resultados[0]
    print(f"\n=== VALIDAÇÃO ({len(configs)} combinações) ===")
    print(f"  só TrOCR: CER {base_val:.2%}")
    for c, cfg in resultados[:5]:
        print(f"  CER {c:.2%}   {descrever(cfg)}")
    if melhor_cer >= base_val:
        print("  -> nenhuma combinação melhora a validação: fica só o TrOCR")
        melhor = (None, None, False, None)
    print(f"\nescolhido: {descrever(melhor)}")

    ## ---- aplicar ao teste (passo a passo, para ver o que cada parte vale)
    corretor_test = Corretor(lex_test)
    razao, conf, fusao, lexopt = melhor
    passos = [("só TrOCR", (None, None, False, None)),
              ("+ escolha da linha", (razao, conf, False, None)),
              ("+ fusão de palavras", (razao, conf, fusao, None)),
              ("+ léxico", (razao, conf, fusao, lexopt))]
    print(f"\n=== TESTE ({len(test)} linhas) ===")
    print(f"  {'só PyLaia':<22} CER {cer(test, [r['pylaia'] for r in test]):.2%}")
    vistos = set()
    for nome, cfg in passos:
        if cfg in vistos:
            continue
        vistos.add(cfg)
        textos, origens = aplicar(test, cfg, lex_test, corretor_test)
        corpo = [i for i, r in enumerate(test) if r["tipo"] == "corpo"]
        c_corpo = cer([test[i] for i in corpo], [textos[i] for i in corpo])
        print(f"  {nome:<22} CER {cer(test, textos):.2%}  (corpo {c_corpo:.2%}, "
              f"WER {jiwer.wer([r['texto'] for r in test], [t or ' ' for t in textos]):.2%})")
    oraculo = [min((r["trocr"], r["pylaia"]), key=lambda t: jiwer.cer(r["texto"], t or " ")) for r in test]
    print(f"  {'(oráculo: o melhor dos dois em cada linha)':<22} CER {cer(test, oraculo):.2%}")

    ## ---- guardar
    ## regras escolhidas + léxico (train+val), para a API combinar os modelos da mesma forma
    ## (o exportar_modelos.py copia este ficheiro)
    with open(os.path.join(RESULTS, "combinacao.json"), "w", encoding="utf-8") as fp:
        json.dump({"razao": razao, "conf": conf, "fusao": fusao,
                   "lexico_freq_min": lexopt[0] if lexopt else None,
                   "lexico_so_confirmado": lexopt[1] if lexopt else None,
                   "descricao": descrever(melhor), "cer_val": melhor_cer,
                   "lexico": dict(lex_test.most_common())}, fp, ensure_ascii=False, indent=1)
    textos_val, origens_val = aplicar(val, melhor, lex_val, corretor_val)
    guardar("val", val, textos_val, origens_val)
    textos, origens = aplicar(test, melhor, lex_test, corretor_test)
    guardar("test", test, textos, origens)
    print(f"\nlinhas do teste em que se usou o PyLaia: {origens.count('pylaia')}")

    mudancas = os.path.join(RESULTS, "pos_correcao_test.tsv")
    n_mud = n_melhor = n_pior = 0
    with open(mudancas, "w", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp, delimiter="\t")
        w.writerow(["ficheiro", "origem", "cer_trocr", "cer_novo", "etiqueta", "trocr", "pylaia", "novo"])
        for r, t, o in zip(test, textos, origens):
            if t == r["trocr"]:
                continue
            a, b = jiwer.cer(r["texto"], r["trocr"] or " "), jiwer.cer(r["texto"], t or " ")
            n_mud += 1; n_melhor += b < a; n_pior += b > a
            w.writerow([r["ficheiro"], o, f"{a:.3f}", f"{b:.3f}", r["texto"], r["trocr"], r["pylaia"], t])
    print(f"linhas alteradas: {n_mud} (melhoraram {n_melhor}, pioraram {n_pior}) -> {mudancas}")
    print(f"previsões em {predictions_path('combinado', 'test')}")
    print("\n-> compara com: python evaluation\\avaliar.py trocr pylaia combinado")
