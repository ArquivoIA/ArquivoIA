# Gráficos e tabela para o RELATÓRIO, a comparar o TrOCR e o PyLaia (e o combinado, se existir).
# Env arquivoia, na pasta research/:
#   python evaluation\avaliar.py trocr pylaia combinado      (primeiro: gera results/avaliacao_test.json)
#   python evaluation\graficos_relatorio.py
#   python evaluation\graficos_relatorio.py --conjunto val
#
# Lê:
#   results/avaliacao_<conjunto>.json        métricas por linha de cada modelo (do avaliar.py)
#   models/trocr/checkpoint-*/trainer_state.json   curvas do treino do TrOCR
#   models/pylaia/<nome>/**/metrics.csv      curvas do treino do PyLaia
#   results/avaliacao_sem_mascara.json, avaliacao_com_mascara.json   (evolução, se existirem)
#
# Grava em results/relatorio/:
#   1_treino.png          CER de validação e loss por época, dos dois modelos
#   2_metricas.png        CER (global, corpo, margem) e WER de cada modelo
#   3_cer_por_pagina.png  CER de cada página do conjunto
#   4_distribuicao.png    % de linhas com CER até X (curva acumulada)
#   5_revisao.png         CER que sobra se se rever à mão as linhas de menor confiança
#   6_trocr_vs_pylaia.png CER de cada linha num modelo contra o outro (complementaridade)
#   7_evolucao.png        CER do TrOCR no teste ao longo do projeto
#   metricas.md / metricas.csv   tabela com os números (para copiar para o relatório)
import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import jiwer
import matplotlib

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from pipeline.paths import RESULTS, TROCR_MODEL, PYLAIA_MODEL

NOMES = {"trocr": "TrOCR", "pylaia": "PyLaia", "combinado": "Combinado"}
CORES = {"trocr": "#1f77b4", "pylaia": "#ff7f0e", "combinado": "#2ca02c"}
DPI = 200

## evolução do CER do TrOCR no teste. A 1ª etapa não tem ficheiro (foi antes de se guardar o
## avaliacao_*.json): valor medido com a segmentação antiga.
EVOLUCAO = [
    ("TrOCR inicial\n(segmentação antiga)", 0.2215, None),
    ("nova segmentação\nsem máscara", None, "avaliacao_sem_mascara.json"),
    ("nova segmentação\ncom máscara", None, "avaliacao_com_mascara.json"),
    ("TrOCR retreinado", None, "avaliacao_{conj}.json:trocr"),
    ("TrOCR + PyLaia\n(combinado)", None, "avaliacao_{conj}.json:combinado"),
]


## ---------------------------------------------------------------- DADOS

def ler_avaliacao(conj):
    path = os.path.join(RESULTS, f"avaliacao_{conj}.json")
    if not os.path.exists(path):
        raise SystemExit(f"❌ falta {path}\n   corre primeiro: python evaluation\\avaliar.py trocr pylaia combinado"
                         + ("" if conj == "test" else f" --conjunto {conj}"))
    with open(path, encoding="utf-8") as fp:
        d = json.load(fp)
    modelos = [m for m in NOMES if m in d["linhas"]] + [m for m in d["linhas"] if m not in NOMES]
    return d, modelos


def cer_de(linhas):
    return jiwer.cer([l["texto"] for l in linhas], [l["previsto"] or " " for l in linhas]) if linhas else float("nan")


def wer_de(linhas):
    return jiwer.wer([l["texto"] for l in linhas], [l["previsto"] or " " for l in linhas]) if linhas else float("nan")


def ordem_pagina(p):
    return int(p) if str(p).isdigit() else 10 ** 6


def hist_trocr():
    """(épocas, cer_val, loss_treino[(época, loss)], loss_val) do trainer_state.json mais completo."""
    cand = glob.glob(os.path.join(TROCR_MODEL, "checkpoint-*", "trainer_state.json"))
    cand += glob.glob(os.path.join(TROCR_MODEL, "trainer_state.json"))
    if not cand:
        return None
    path = max(cand, key=lambda p: (json.load(open(p, encoding="utf-8")).get("global_step", 0),
                                    os.path.getmtime(p)))
    h = json.load(open(path, encoding="utf-8")).get("log_history", [])
    val = [x for x in h if "eval_cer" in x]
    return {"ep_val": [x["epoch"] for x in val], "cer_val": [x["eval_cer"] for x in val],
            "loss_val": [x.get("eval_loss") for x in val],
            "ep_tr": [x["epoch"] for x in h if "loss" in x], "loss_tr": [x["loss"] for x in h if "loss" in x],
            "origem": path}


def hist_pylaia():
    """Junta os metrics.csv da experiência (o --continuar cria versões novas); por época fica a
    última linha com cada coluna."""
    ficheiros = sorted(glob.glob(os.path.join(PYLAIA_MODEL, "**", "metrics.csv"), recursive=True),
                       key=os.path.getmtime)
    if not ficheiros:
        return None
    por_epoca = defaultdict(dict)
    for f in ficheiros:
        with open(f, encoding="utf-8") as fp:
            for r in csv.DictReader(fp):
                if r.get("epoch") in (None, ""):
                    continue
                e = int(float(r["epoch"]))
                for k, v in r.items():
                    if v not in (None, "") and k != "epoch":
                        try:
                            por_epoca[e][k] = float(v)
                        except ValueError:
                            pass
    ep = sorted(e for e in por_epoca if "va_cer" in por_epoca[e])
    if not ep:
        return None
    g = lambda k: [por_epoca[e].get(k) for e in ep]
    return {"ep": ep, "va_cer": g("va_cer"), "tr_cer": g("tr_cer"), "va_loss": g("va_loss"),
            "tr_loss": g("tr_loss"), "origem": os.path.dirname(ficheiros[-1])}


## ---------------------------------------------------------------- GRÁFICOS

def marcar_melhor(ax, x, y, cor):
    i = min(range(len(y)), key=y.__getitem__)
    ax.scatter([x[i]], [y[i]], s=140, facecolors="none", edgecolors="black", zorder=3)
    ax.annotate(f"melhor: {y[i]:.1f}%\n(época {x[i]:.0f})", (x[i], y[i]), textcoords="offset points",
                xytext=(-70, 25), fontsize=9)


def g_treino(plt):
    t, p = hist_trocr(), hist_pylaia()
    if not t and not p:
        print(f"⚠️ sem curvas de treino (nem {TROCR_MODEL}\\checkpoint-*\\trainer_state.json "
              f"nem {PYLAIA_MODEL}\\...\\metrics.csv): 1_treino.png não foi feito")
        return None
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    if t:
        ax[0, 0].plot(t["ep_val"], [c * 100 for c in t["cer_val"]], "o-", ms=3, color=CORES["trocr"], label="validação")
        marcar_melhor(ax[0, 0], t["ep_val"], [c * 100 for c in t["cer_val"]], CORES["trocr"])
        ax[1, 0].plot(t["ep_tr"], t["loss_tr"], lw=0.8, alpha=0.6, color="gray", label="treino")
        lv = [(e, l) for e, l in zip(t["ep_val"], t["loss_val"]) if l is not None]
        ax[1, 0].plot([e for e, _ in lv], [l for _, l in lv], "o-", ms=3, color=CORES["trocr"], label="validação")
        print(f"   TrOCR: {len(t['ep_val'])} épocas ({t['origem']})")
    if p:
        ax[0, 1].plot(p["ep"], [c * 100 for c in p["va_cer"]], "o-", ms=2, color=CORES["pylaia"], label="validação")
        tr = [(e, c) for e, c in zip(p["ep"], p["tr_cer"]) if c is not None]
        if tr:
            ax[0, 1].plot([e for e, _ in tr], [c * 100 for _, c in tr], lw=1, color="gray", label="treino")
        marcar_melhor(ax[0, 1], p["ep"], [c * 100 for c in p["va_cer"]], CORES["pylaia"])
        for k, cor, lab in (("tr_loss", "gray", "treino"), ("va_loss", CORES["pylaia"], "validação")):
            pts = [(e, l) for e, l in zip(p["ep"], p[k]) if l is not None]
            if pts:
                ax[1, 1].plot([e for e, _ in pts], [l for _, l in pts], lw=1, color=cor, label=lab)
        print(f"   PyLaia: {len(p['ep'])} épocas ({p['origem']})")
    for j, nome in enumerate(("TrOCR", "PyLaia")):
        ax[0, j].set(title=f"{nome}: CER por época", xlabel="época", ylabel="CER (%)")
        ax[1, j].set(title=f"{nome}: loss por época", xlabel="época", ylabel="loss" + (" (CTC)" if j else ""))
        for a in ax[:, j]:
            a.grid(alpha=0.3)
            if a.lines:
                a.legend()
    fig.tight_layout()
    return fig


def g_metricas(plt, d, modelos):
    grupos = [("CER global", "cer"), ("CER corpo", "cer_corpo"), ("CER margem", "cer_margem"), ("WER global", "wer")]
    fig, ax = plt.subplots(figsize=(10, 5))
    w = 0.8 / len(modelos)
    for i, m in enumerate(modelos):
        v = [d["resumo"][m].get(k, float("nan")) * 100 for _, k in grupos]
        b = ax.bar([g + (i - (len(modelos) - 1) / 2) * w for g in range(len(grupos))], v, w,
                   color=CORES.get(m), label=NOMES.get(m, m))
        ax.bar_label(b, fmt="%.1f", fontsize=8, padding=2)
    ax.set_xticks(range(len(grupos)), [g for g, _ in grupos])
    ax.set(ylabel="%", title=f"Métricas por modelo ({d['resumo'][modelos[0]]['linhas']} linhas)")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    return fig


def g_paginas(plt, d, modelos):
    paginas = sorted({l["pagina"] for l in d["linhas"][modelos[0]]}, key=ordem_pagina)
    fig, ax = plt.subplots(figsize=(max(10, len(paginas) * 0.9), 5))
    w = 0.8 / len(modelos)
    for i, m in enumerate(modelos):
        v = [cer_de([l for l in d["linhas"][m] if l["pagina"] == p]) * 100 for p in paginas]
        ax.bar([x + (i - (len(modelos) - 1) / 2) * w for x in range(len(paginas))], v, w,
               color=CORES.get(m), label=NOMES.get(m, m))
    ax.set_xticks(range(len(paginas)), [f"p{p}" for p in paginas])
    ax.set(ylabel="CER (%)", title="CER por página")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    return fig


def g_distribuicao(plt, d, modelos):
    fig, ax = plt.subplots(figsize=(8, 5))
    for m in modelos:
        c = sorted(min(l["cer"] * 100, 100) for l in d["linhas"][m])
        n = len(c)
        ax.step(c, [(i + 1) / n * 100 for i in range(n)], where="post", color=CORES.get(m),
                label=f"{NOMES.get(m, m)}  ({sum(x == 0 for x in c) / n:.0%} perfeitas, "
                      f"{sum(x <= 10 for x in c) / n:.0%} com CER ≤ 10%)")
    ax.axvline(10, color="gray", ls=":")
    ax.set(xlabel="CER da linha (%)", ylabel="% de linhas com CER até X", title="Distribuição do CER por linha",
           xlim=(0, 100), ylim=(0, 100))
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def g_revisao(plt, d, modelos):
    """Rever à mão as k linhas de MENOR confiança (ficam certas): que CER sobra?"""
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for m in modelos:
        L = [l for l in d["linhas"][m] if l.get("confianca") is not None]
        if not L:
            continue
        total = sum(len(l["texto"]) for l in L)
        erros = [l["cer"] * len(l["texto"]) for l in L]
        ordem = sorted(range(len(L)), key=lambda i: L[i]["confianca"])
        resto, xs, ys = sum(erros), [0], [sum(erros) / total * 100]
        for k, i in enumerate(ordem, 1):
            resto -= erros[i]
            xs.append(k / len(L) * 100)
            ys.append(resto / total * 100)
        ax[0].plot(xs, ys, color=CORES.get(m), label=NOMES.get(m, m))
        ## calibração: CER médio por intervalo de confiança
        bins = [i / 10 for i in range(11)]
        cx, cy = [], []
        for a, b in zip(bins, bins[1:]):
            g = [l for l in L if a <= l["confianca"] < b or (b == 1 and l["confianca"] == 1)]
            if len(g) >= 3:
                cx.append((a + b) / 2)
                cy.append(cer_de(g) * 100)
        ax[1].plot(cx, cy, "o-", color=CORES.get(m), label=NOMES.get(m, m))
    ax[0].set(xlabel="% de linhas revistas (as de menor confiança primeiro)", ylabel="CER restante (%)",
              title="Revisão humana guiada pela confiança")
    ax[1].set(xlabel="confiança do modelo", ylabel="CER (%) das linhas nesse intervalo",
              title="A confiança separa as linhas boas das más?")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    return fig


def g_dispersao(plt, d):
    if "trocr" not in d["linhas"] or "pylaia" not in d["linhas"]:
        return None
    p = {l["ficheiro"]: l for l in d["linhas"]["pylaia"]}
    pares = [(min(l["cer"], 1.5) * 100, min(p[l["ficheiro"]]["cer"], 1.5) * 100, l["tipo"])
             for l in d["linhas"]["trocr"] if l["ficheiro"] in p]
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    for tipo, cor in (("corpo", "tab:blue"), ("margem", "tab:red")):
        g = [x for x in pares if (x[2] == "corpo") == (tipo == "corpo")]
        ax.scatter([x[0] for x in g], [x[1] for x in g], s=14, alpha=0.5, color=cor, label=f"{tipo} ({len(g)})")
    ax.plot([0, 150], [0, 150], color="gray", ls="--")
    melhor_t = sum(a < b for a, b, _ in pares)
    melhor_p = sum(b < a for a, b, _ in pares)
    ax.text(100, 8, f"PyLaia melhor\n{melhor_p} linhas", ha="center", fontsize=9)
    ax.text(25, 135, f"TrOCR melhor\n{melhor_t} linhas", ha="center", fontsize=9)
    ax.set(xlabel="CER TrOCR (%)", ylabel="CER PyLaia (%)", title="CER por linha: TrOCR vs PyLaia",
           xlim=(0, 150), ylim=(0, 150))
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def g_evolucao(plt, d, conj):
    pts = []
    for nome, valor, fonte in EVOLUCAO:
        if fonte:
            f, _, modelo = fonte.format(conj=conj).partition(":")
            path = os.path.join(RESULTS, f)
            if not os.path.exists(path):
                continue
            r = json.load(open(path, encoding="utf-8"))["resumo"]
            r = r.get(modelo or "trocr")
            if not r:
                continue
            valor = r["cer"]
        elif conj != "test":
            continue
        pts.append((nome, valor * 100))
    if len(pts) < 2:
        return None
    fig, ax = plt.subplots(figsize=(10, 4.8))
    b = ax.bar(range(len(pts)), [v for _, v in pts],
               color=["#9ecae1"] * (len(pts) - 1) + [CORES["combinado"] if "combinado" in pts[-1][0] else CORES["trocr"]])
    ax.bar_label(b, fmt="%.2f%%")
    ax.set_xticks(range(len(pts)), [n for n, _ in pts], fontsize=9)
    ax.set(ylabel="CER (%)", title=f"Evolução do CER no conjunto de {conj}")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    return fig


## ---------------------------------------------------------------- TABELA

def tabela(d, modelos, pasta):
    cols = ["modelo", "linhas", "CER", "CER corpo", "CER margem", "WER", "linhas perfeitas", "linhas CER ≤ 10%"]
    rows = []
    for m in modelos:
        r, L = d["resumo"][m], d["linhas"][m]
        n = len(L)
        rows.append([NOMES.get(m, m), str(n), f"{r['cer']:.2%}", f"{r.get('cer_corpo', float('nan')):.2%}",
                     f"{r.get('cer_margem', float('nan')):.2%}", f"{r['wer']:.2%}",
                     f"{sum(l['cer'] == 0 for l in L) / n:.1%}", f"{sum(l['cer'] <= 0.1 for l in L) / n:.1%}"])
    t, p = hist_trocr(), hist_pylaia()
    extra = []
    if t and t["cer_val"]:
        i = min(range(len(t["cer_val"])), key=t["cer_val"].__getitem__)
        extra.append(f"- TrOCR: melhor CER de validação {t['cer_val'][i]:.2%} na época {t['ep_val'][i]:.0f} "
                     f"({len(t['ep_val'])} épocas)")
    if p:
        i = min(range(len(p["va_cer"])), key=p["va_cer"].__getitem__)
        extra.append(f"- PyLaia: melhor CER de validação {p['va_cer'][i]:.2%} na época {p['ep'][i]} "
                     f"({len(p['ep'])} épocas)")
    with open(os.path.join(pasta, "metricas.md"), "w", encoding="utf-8") as fp:
        fp.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in rows:
            fp.write("| " + " | ".join(r) + " |\n")
        if extra:
            fp.write("\n" + "\n".join(extra) + "\n")
    with open(os.path.join(pasta, "metricas.csv"), "w", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp, delimiter=";")
        w.writerow(cols)
        w.writerows(rows)
    print("\n" + open(os.path.join(pasta, "metricas.md"), encoding="utf-8").read())


## ---------------------------------------------------------------- MAIN

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Gráficos e tabela para o relatório (TrOCR vs PyLaia).")
    ap.add_argument("--conjunto", default="test", choices=["test", "val"])
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  ## consola do Windows
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d, modelos = ler_avaliacao(args.conjunto)
    pasta = os.path.join(RESULTS, "relatorio")
    os.makedirs(pasta, exist_ok=True)
    print(f"modelos em avaliacao_{args.conjunto}.json: {', '.join(NOMES.get(m, m) for m in modelos)}")

    figs = [("1_treino", lambda: g_treino(plt)),
            ("2_metricas", lambda: g_metricas(plt, d, modelos)),
            ("3_cer_por_pagina", lambda: g_paginas(plt, d, modelos)),
            ("4_distribuicao", lambda: g_distribuicao(plt, d, modelos)),
            ("5_revisao", lambda: g_revisao(plt, d, modelos)),
            ("6_trocr_vs_pylaia", lambda: g_dispersao(plt, d)),
            ("7_evolucao", lambda: g_evolucao(plt, d, args.conjunto))]
    for nome, f in figs:
        fig = f()
        if fig is None:
            continue
        saida = os.path.join(pasta, f"{nome}.png")
        fig.savefig(saida, dpi=DPI)
        plt.close(fig)
        print(f"-> {saida}")
    tabela(d, modelos, pasta)
