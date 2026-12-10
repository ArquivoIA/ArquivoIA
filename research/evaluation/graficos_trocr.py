# Gráficos do TrOCR (env arquivoia).
# Uso, na pasta research/:
#   python evaluation\graficos_trocr.py                 (treino + conjunto test)
#   python evaluation\graficos_trocr.py --conjunto val
#   python evaluation\graficos_trocr.py --mostrar       (abre também as janelas)
#
# 1. results/trocr_treino.png: curvas do treino lidas do trainer_state.json, que o Trainer
#    grava em cada checkpoint de models/trocr/. Mostra a loss de treino e de validação, o CER de
#    validação por época (com a melhor época marcada) e o learning rate.
# 2. results/trocr_<conjunto>.png: análise das previsões do predict.py
#    (results/predictions_trocr_<conjunto>.tsv). Mostra a distribuição do CER por linha, o CER do
#    corpo e da margem, e a confiança contra o CER.
import argparse
import glob
import json
import os
import sys

import jiwer
import matplotlib

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from pipeline.paths import RESULTS, TROCR_MODEL, predictions_path, conjunto
from evaluation.avaliar import LIMIAR, ler_previsoes, normalizar


def ler_historico():
    """log_history do trainer_state.json mais recente (o do último checkpoint tem o treino todo)."""
    candidatos = glob.glob(os.path.join(TROCR_MODEL, "checkpoint-*", "trainer_state.json"))
    candidatos += glob.glob(os.path.join(TROCR_MODEL, "trainer_state.json"))
    if not candidatos:
        return None, None
    path = max(candidatos, key=lambda p: (json.load(open(p, encoding="utf-8")).get("global_step", 0),
                                          os.path.getmtime(p)))
    with open(path, encoding="utf-8") as fp:
        return json.load(fp).get("log_history", []), path


def grafico_treino(plt, hist, origem):
    treino = [h for h in hist if "loss" in h and "epoch" in h]
    val = [h for h in hist if "eval_loss" in h]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    fig.suptitle(f"TrOCR: treino  ({os.path.relpath(origem)})")

    ## loss
    ax[0].plot([h["epoch"] for h in treino], [h["loss"] for h in treino], lw=0.8, alpha=0.6, label="treino")
    if val:
        ax[0].plot([h["epoch"] for h in val], [h["eval_loss"] for h in val], "o-", label="validação")
    ax[0].set(title="Loss", xlabel="época", ylabel="loss")
    ax[0].legend()
    ax[0].grid(alpha=0.3)

    ## CER de validação
    cer = [h for h in val if "eval_cer" in h]
    if cer:
        x = [h["epoch"] for h in cer]
        y = [h["eval_cer"] * 100 for h in cer]
        ax[1].plot(x, y, "o-", color="tab:red")
        i = min(range(len(y)), key=y.__getitem__)
        ax[1].scatter([x[i]], [y[i]], s=150, facecolors="none", edgecolors="black", zorder=3)
        ax[1].annotate(f"melhor: {y[i]:.2f}%\n(época {x[i]:.0f})", (x[i], y[i]),
                       textcoords="offset points", xytext=(10, 15))
    ax[1].set(title="CER de validação", xlabel="época", ylabel="CER (%)")
    ax[1].grid(alpha=0.3)

    ## learning rate
    lr = [h for h in treino if "learning_rate" in h]
    ax[2].plot([h["epoch"] for h in lr], [h["learning_rate"] for h in lr], color="tab:green")
    ax[2].set(title="Learning rate", xlabel="época")
    ax[2].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax[2].grid(alpha=0.3)

    fig.tight_layout()
    return fig, (min(y) if cer else None)


def grafico_previsoes(plt, nome):
    path = predictions_path("trocr", nome)
    if not os.path.exists(path):
        print(f"⚠️ Não existe {path}: corre primeiro  python train\\trocr\\predict.py {nome}")
        return None
    prev = ler_previsoes(path)
    linhas = []
    for l in conjunto(nome):
        if l["ficheiro"] not in prev:
            continue
        real = normalizar(l["texto"])
        previsto = normalizar(prev[l["ficheiro"]]["previsto"])
        conf = prev[l["ficheiro"]].get("confianca")
        linhas.append({
            "tipo": l.get("tipo") or "corpo",
            "cer": jiwer.cer(real, previsto) * 100 if real else (0.0 if not previsto else 100.0),
            "conf": float(conf) if conf not in (None, "") else None,
            "real": real, "previsto": previsto,
        })
    if not linhas:
        print(f"⚠️ Nenhuma previsão em {path} corresponde às linhas do conjunto '{nome}'.")
        return None

    global_cer = jiwer.cer([l["real"] for l in linhas], [l["previsto"] for l in linhas]) * 100
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    fig.suptitle(f"TrOCR: conjunto '{nome}'  ({len(linhas)} linhas, CER global {global_cer:.2f}%)")

    ## distribuição do CER por linha
    cers = [min(l["cer"], 100) for l in linhas]
    ax[0].hist(cers, bins=range(0, 105, 5), color="tab:blue", edgecolor="white")
    perfeitas = sum(c == 0 for c in cers)
    ax[0].set(title=f"CER por linha  ({perfeitas} linhas perfeitas)", xlabel="CER (%)", ylabel="nº de linhas")
    ax[0].grid(alpha=0.3)

    ## corpo vs margem
    tipos = sorted({l["tipo"] for l in linhas})
    valores = []
    for t in tipos:
        g = [l for l in linhas if l["tipo"] == t]
        valores.append(jiwer.cer([l["real"] for l in g], [l["previsto"] for l in g]) * 100)
    barras = ax[1].bar([f"{t}\n({sum(l['tipo'] == t for l in linhas)} linhas)" for t in tipos], valores,
                       color=["tab:blue", "tab:orange", "tab:green"][:len(tipos)])
    ax[1].bar_label(barras, fmt="%.2f%%")
    ax[1].set(title="CER por tipo de linha", ylabel="CER (%)")
    ax[1].grid(alpha=0.3, axis="y")

    ## confiança vs CER
    com_conf = [l for l in linhas if l["conf"] is not None]
    if com_conf:
        ax[2].scatter([l["conf"] for l in com_conf], [min(l["cer"], 100) for l in com_conf], s=12, alpha=0.5)
        ax[2].axvline(LIMIAR, color="red", ls="--", label=f"limiar de revisão ({LIMIAR})")
        abaixo = sum(l["conf"] < LIMIAR for l in com_conf)
        ax[2].legend(title=f"{abaixo} linhas para revisão")
    ax[2].set(title="Confiança vs CER", xlabel="confiança do modelo", ylabel="CER (%)")
    ax[2].grid(alpha=0.3)

    fig.tight_layout()
    return fig


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Gráficos do treino e das previsões do TrOCR.")
    p.add_argument("--conjunto", default="test", choices=["test", "val"])
    p.add_argument("--mostrar", action="store_true", help="abre os gráficos numa janela")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  ## consola do Windows
    if not args.mostrar:
        matplotlib.use("Agg")  ## só grava os PNG
    import matplotlib.pyplot as plt

    os.makedirs(RESULTS, exist_ok=True)

    hist, origem = ler_historico()
    if hist:
        fig, melhor = grafico_treino(plt, hist, origem)
        saida = os.path.join(RESULTS, "trocr_treino.png")
        fig.savefig(saida, dpi=120)
        print(f"-> {saida}" + (f"   (melhor CER de validação: {melhor:.2f}%)" if melhor is not None else ""))
    else:
        print(f"⚠️ Não encontrei trainer_state.json em {TROCR_MODEL} (checkpoint-*/): "
              f"o gráfico do treino precisa dos checkpoints do train.py.")

    fig = grafico_previsoes(plt, args.conjunto)
    if fig:
        saida = os.path.join(RESULTS, f"trocr_{args.conjunto}.png")
        fig.savefig(saida, dpi=120)
        print(f"-> {saida}")

    if args.mostrar:
        plt.show()
