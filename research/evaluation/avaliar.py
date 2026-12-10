# Avalia e COMPARA os modelos a partir das previsões que cada um guardou em
# results/predictions_<modelo>_<conjunto>.tsv (colunas: ficheiro, previsto[, confianca]).
# As métricas são calculadas aqui, da mesma forma para todos os modelos.
#
# Uso (env arquivoia, na pasta research/):
#   python evaluation/avaliar.py trocr               # um modelo
#   python evaluation/avaliar.py trocr pylaia        # compara os dois
#   python evaluation/avaliar.py trocr pylaia --conjunto val
#
# Mostra o CER/WER global, do corpo e da margem, se a confiança separa bem as linhas boas das
# más e as piores linhas. Guarda tudo em results/avaliacao_<conjunto>.json.
import os, sys, csv, json, argparse, unicodedata
import jiwer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from pipeline.paths import RESULTS, predictions_path, conjunto

LIMIAR = 0.8  # abaixo disto a linha vai para revisão humana


def normalizar(texto):
    """A mesma normalização para o texto real e para as previsões de TODOS os modelos:
    acentos compostos (NFC) e espaços simples (as labels têm espaços duplos e tabs)."""
    return " ".join(unicodedata.normalize("NFC", texto or "").split())


def ler_previsoes(path):
    with open(path, encoding="utf-8", newline="") as fp:
        return {r["ficheiro"]: r for r in csv.DictReader(fp, delimiter="\t")}


def cer(itens):
    return jiwer.cer([r["texto"] for r in itens], [r["previsto"] for r in itens]) if itens else float("nan")


def wer(itens):
    return jiwer.wer([r["texto"] for r in itens], [r["previsto"] for r in itens]) if itens else float("nan")


def avaliar(modelo, linhas, nome_conjunto):
    path = predictions_path(modelo, nome_conjunto)
    if not os.path.exists(path):
        raise SystemExit(f"Não existe {path}: corre primeiro o predict.py do modelo '{modelo}'.")
    prev = ler_previsoes(path)

    em_falta = [l["ficheiro"] for l in linhas if l["ficheiro"] not in prev]
    if em_falta:
        print(f"⚠️ {modelo}: {len(em_falta)} linhas sem previsão (contam como texto vazio), ex: {em_falta[:3]}")

    resultados = []
    for l in linhas:
        p = prev.get(l["ficheiro"], {})
        r = {**l, "texto": normalizar(l["texto"]), "tipo": l.get("tipo", "corpo"),
             "previsto": normalizar(p.get("previsto", ""))}
        if p.get("confianca"):
            r["confianca"] = float(p["confianca"])
        r["cer"] = round(jiwer.cer(r["texto"], r["previsto"]), 3)
        resultados.append(r)

    print(f"\n================ {modelo.upper()} ================")
    print(f"CER global: {cer(resultados):.1%} | WER {wer(resultados):.1%}  ({len(resultados)} linhas)")
    for tipo in ["corpo", "margem"]:
        itens = [r for r in resultados if r["tipo"] == tipo]
        if itens:
            print(f"  {tipo:<7} CER {cer(itens):.1%} | WER {wer(itens):.1%}  ({len(itens)} linhas)")

    ## A CONFIANÇA SERVE PARA VERIFICAR? (as linhas marcadas para rever devem ter CER maior)
    if all("confianca" in r for r in resultados):
        baixa = [r for r in resultados if r["confianca"] < LIMIAR]
        alta = [r for r in resultados if r["confianca"] >= LIMIAR]
        print(f"\nLimiar de confiança {LIMIAR}:")
        print(f"  para rever: {len(baixa)} linhas, CER {cer(baixa):.1%}")
        print(f"  aceites:    {len(alta)} linhas, CER {cer(alta):.1%}")

    ## AS PIORES LINHAS
    print("\n10 piores linhas:")
    for r in sorted(resultados, key=lambda r: -r["cer"])[:10]:
        conf = f" conf {r['confianca']:.2f}" if "confianca" in r else ""
        print(f"  [{r['ficheiro']}] CER {r['cer']:.0%}{conf}")
        print(f"     real:     {r['texto']}")
        print(f"     previsto: {r['previsto']}")

    resumo = {"cer": cer(resultados), "wer": wer(resultados), "linhas": len(resultados)}
    for tipo in ["corpo", "margem"]:
        itens = [r for r in resultados if r["tipo"] == tipo]
        resumo[f"cer_{tipo}"] = cer(itens) if itens else None
    return resumo, resultados


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("modelos", nargs="+", help="ex: trocr pylaia")
    parser.add_argument("--conjunto", default="test", choices=["val", "test"])
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  ## consola do Windows

    ## só as imagens originais das páginas do conjunto (o mesmo para todos os modelos)
    linhas = conjunto(args.conjunto)
    if not linhas:
        raise SystemExit("Nenhuma linha no conjunto: corre o pipeline/segmentation.py e o pipeline/split.py primeiro.")

    resumos, detalhe = {}, {}
    for m in args.modelos:
        resumos[m], detalhe[m] = avaliar(m, linhas, args.conjunto)

    if len(resumos) > 1:
        print(f"\n================ COMPARAÇÃO ({args.conjunto}, {len(linhas)} linhas) ================")
        print(f"{'modelo':<10} {'CER':>7} {'WER':>7} {'CER corpo':>10} {'CER margem':>11}")
        fmt = lambda v: f"{v:.1%}" if v is not None else "-"
        for m, r in sorted(resumos.items(), key=lambda x: x[1]["cer"]):
            print(f"{m:<10} {fmt(r['cer']):>7} {fmt(r['wer']):>7} {fmt(r['cer_corpo']):>10} {fmt(r['cer_margem']):>11}")

    os.makedirs(RESULTS, exist_ok=True)
    saida = os.path.join(RESULTS, f"avaliacao_{args.conjunto}.json")
    with open(saida, "w", encoding="utf-8") as fp:
        json.dump({"resumo": resumos, "linhas": detalhe}, fp, ensure_ascii=False, indent=1)
    print(f"\nResultados guardados em {saida}")
