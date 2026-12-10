# Revisão das linhas suspeitas, usando os dois modelos (env arquivoia).
# Uso, na pasta research/:
#   python evaluation\revisao.py                     (conjunto test)
#   python evaluation\revisao.py --conjunto val
#
# Precisa das previsões dos dois modelos:
#   results\predictions_trocr_<conjunto>.tsv   (python train\trocr\predict.py test)
#   results\predictions_pylaia_<conjunto>.tsv  (python train\pylaia\predict.py --conjunto test)
#
# O que faz:
# 1. Marca as linhas suspeitas:
#    - etiqueta_errada: o TrOCR e o PyLaia concordam entre si mas os dois discordam da etiqueta.
#      Quase sempre é um recorte desalinhado na segmentação (a imagem tem outra linha).
#    - inventada: o TrOCR tem confiança alta mas o texto está muito errado (alucinação).
#    - ilegivel: a etiqueta tem [?] (partes ilegíveis): nenhum modelo a pode acertar.
#    - discordam: os dois modelos leem coisas muito diferentes.
# 2. Mostra o CER por página (para ver páginas como a p83 que puxam o resultado para baixo).
# 3. Simula a revisão humana com os dois modelos: TrOCR dá o texto e a linha vai para revisão
#    se a confiança for baixa OU se o PyLaia discordar. Compara com usar só a confiança.
# 4. Grava:
#    results\revisao_<conjunto>.tsv                  todas as linhas com as métricas e os motivos
#    results\revisao_<conjunto>\index.html           página para ver as imagens das suspeitas
#    results\revisao_<conjunto>\img\                 cópia dos recortes das linhas suspeitas
import argparse
import csv
import html
import os
import shutil
import sys
from collections import defaultdict

import jiwer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from pipeline.paths import LINHAS, RESULTS, predictions_path, conjunto
from evaluation.avaliar import LIMIAR, ler_previsoes, normalizar

## limiares (CER entre 0 e 1)
ERRADA = 0.5        ## acima disto a previsão está "muito errada"
CONCORDAM = 0.25    ## abaixo disto os dois modelos "concordam"
DISCORDAM = 0.3     ## acima disto os dois modelos "discordam"
CONF_ALTA = 0.8     ## confiança do TrOCR considerada alta


def cer(ref, hip):
    if not ref:
        return 0.0 if not hip else 1.0
    return jiwer.cer(ref, hip)


def diferenca(a, b):
    """Diferença simétrica entre duas previsões (0 = iguais)."""
    if not a and not b:
        return 0.0
    return max(cer(a, b), cer(b, a)) if a and b else 1.0


def cer_total(linhas, campo):
    linhas = [l for l in linhas if l["real"]]
    if not linhas:
        return float("nan")
    return jiwer.cer([l["real"] for l in linhas], [l[campo] for l in linhas])


def ler_modelo(modelo, nome):
    path = predictions_path(modelo, nome)
    if not os.path.exists(path):
        raise SystemExit(f"❌ Não existe {path}. Corre primeiro o predict.py do {modelo} no conjunto '{nome}'.")
    return ler_previsoes(path)


def motivos(l):
    m = []
    if "[?]" in l["real_bruto"]:
        m.append("ilegivel")
    if l["cer_trocr"] >= ERRADA and l["cer_pylaia"] >= ERRADA and l["dif"] <= CONCORDAM:
        m.append("etiqueta_errada")
    elif l["cer_trocr"] >= ERRADA and l["conf_trocr"] is not None and l["conf_trocr"] >= CONF_ALTA:
        m.append("inventada")
    if l["dif"] >= DISCORDAM and "etiqueta_errada" not in m:
        m.append("discordam")
    return m


def simular(linhas, regra):
    """Linhas que a regra manda rever são corrigidas por uma pessoa (ficam certas);
    as outras ficam com o texto do TrOCR. Devolve (nº a rever, CER das aceites, CER final)."""
    rever = [l for l in linhas if regra(l)]
    aceites = [l for l in linhas if not regra(l)]
    final = [{**l, "final": l["real"] if regra(l) else l["trocr"]} for l in linhas]
    return len(rever), cer_total(aceites, "trocr"), cer_total(final, "final")


def pagina_html(suspeitas, pasta, nome):
    linhas_html = []
    for i, l in enumerate(suspeitas, 1):
        conf = f"{l['conf_trocr']:.2f}" if l["conf_trocr"] is not None else "-"
        linhas_html.append(f"""
<section>
  <h2>{i}. {html.escape(l['ficheiro'])} <small>página {html.escape(str(l['pagina']))} · {html.escape(l['tipo'])}</small></h2>
  <p class="tags">{' '.join(f'<span class="{m}">{m}</span>' for m in l['motivos'])}</p>
  <img src="img/{html.escape(l['ficheiro'])}" alt="{html.escape(l['ficheiro'])}">
  <table>
    <tr><th>etiqueta</th><td>{html.escape(l['real_bruto'])}</td><td></td></tr>
    <tr><th>TrOCR</th><td>{html.escape(l['trocr'])}</td><td>CER {l['cer_trocr']:.0%} · conf {conf}</td></tr>
    <tr><th>PyLaia</th><td>{html.escape(l['pylaia'])}</td><td>CER {l['cer_pylaia']:.0%}</td></tr>
  </table>
</section>""")
    with open(os.path.join(pasta, "index.html"), "w", encoding="utf-8") as fp:
        fp.write(f"""<!DOCTYPE html>
<html lang="pt"><head><meta charset="utf-8"><title>Revisão {nome}</title>
<style>
body {{ font-family: system-ui, sans-serif; max-width: 1100px; margin: 0 auto; padding: 16px; background: #fafafa; color: #222; }}
section {{ background: #fff; border: 1px solid #ddd; border-radius: 6px; padding: 12px 16px; margin: 14px 0; }}
h2 {{ font-size: 16px; margin: 0 0 6px; }} small {{ color: #777; font-weight: normal; }}
img {{ max-width: 100%; border: 1px solid #ccc; background: #fff; margin: 6px 0; }}
table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
th {{ text-align: left; width: 80px; color: #555; vertical-align: top; padding: 3px 8px 3px 0; }}
td {{ padding: 3px 8px 3px 0; vertical-align: top; }} td:last-child {{ white-space: nowrap; color: #777; width: 1%; }}
.tags span {{ font-size: 12px; padding: 2px 8px; border-radius: 10px; margin-right: 4px; color: #fff; }}
.etiqueta_errada {{ background: #c0392b; }} .inventada {{ background: #d35400; }}
.ilegivel {{ background: #7f8c8d; }} .discordam {{ background: #2471a3; }}
</style></head><body>
<h1>Linhas suspeitas: conjunto '{nome}' ({len(suspeitas)})</h1>
<p><b>etiqueta_errada</b>: os dois modelos concordam entre si mas não com a etiqueta (recorte desalinhado?) ·
<b>inventada</b>: TrOCR seguro mas errado · <b>ilegivel</b>: etiqueta com [?] ·
<b>discordam</b>: os modelos leem coisas diferentes</p>
{''.join(linhas_html)}
</body></html>""")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Revisão das linhas suspeitas com o TrOCR e o PyLaia.")
    p.add_argument("--conjunto", default="test", choices=["test", "val"])
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  ## consola do Windows

    trocr, pylaia = ler_modelo("trocr", args.conjunto), ler_modelo("pylaia", args.conjunto)
    linhas = []
    for it in conjunto(args.conjunto):
        f = it["ficheiro"]
        t, pl = trocr.get(f, {}), pylaia.get(f, {})
        l = {
            "ficheiro": f, "pagina": it["pagina"], "tipo": it.get("tipo") or "corpo",
            "real_bruto": " ".join((it["texto"] or "").split()),
            "real": normalizar(it["texto"]),
            "trocr": normalizar(t.get("previsto", "")), "pylaia": normalizar(pl.get("previsto", "")),
            "conf_trocr": float(t["confianca"]) if t.get("confianca") else None,
            "conf_pylaia": float(pl["confianca"]) if pl.get("confianca") else None,
        }
        l["cer_trocr"], l["cer_pylaia"] = cer(l["real"], l["trocr"]), cer(l["real"], l["pylaia"])
        l["dif"] = diferenca(l["trocr"], l["pylaia"])
        l["motivos"] = motivos(l)
        linhas.append(l)
    if not linhas:
        raise SystemExit("Nenhuma linha no conjunto.")

    ## 1. LINHAS SUSPEITAS
    ordem = {"etiqueta_errada": 0, "inventada": 1, "ilegivel": 2, "discordam": 3}
    suspeitas = sorted([l for l in linhas if l["motivos"]],
                       key=lambda l: (min(ordem[m] for m in l["motivos"]), -max(l["cer_trocr"], l["cer_pylaia"])))
    contagem = defaultdict(int)
    for l in suspeitas:
        for m in l["motivos"]:
            contagem[m] += 1
    print(f"\n=== LINHAS SUSPEITAS ({args.conjunto}: {len(suspeitas)} de {len(linhas)}) ===")
    for m in ordem:
        print(f"  {m:<16} {contagem[m]:>4}")

    ## quanto valeria o CER sem as linhas com etiqueta errada / ilegível?
    limpas = [l for l in linhas if not ({"etiqueta_errada", "ilegivel"} & set(l["motivos"]))]
    print(f"\nCER com todas as linhas:              TrOCR {cer_total(linhas, 'trocr'):.1%} | "
          f"PyLaia {cer_total(linhas, 'pylaia'):.1%}  ({len(linhas)} linhas)")
    print(f"CER sem etiqueta_errada e ilegivel:   TrOCR {cer_total(limpas, 'trocr'):.1%} | "
          f"PyLaia {cer_total(limpas, 'pylaia'):.1%}  ({len(limpas)} linhas)")
    print("   (estimativa: confirma as etiquetas_erradas na página de revisão antes de as tirar)")

    ## 2. CER POR PÁGINA
    por_pag = defaultdict(list)
    for l in linhas:
        por_pag[str(l["pagina"])].append(l)
    print("\n=== CER POR PÁGINA (piores primeiro) ===")
    print(f"{'página':<8} {'linhas':>6} {'TrOCR':>7} {'PyLaia':>7}  suspeitas")
    for pag, ls in sorted(por_pag.items(), key=lambda x: -max(cer_total(x[1], "trocr"), cer_total(x[1], "pylaia"))):
        n_susp = sum(bool(l["motivos"]) for l in ls)
        print(f"p{pag:<7} {len(ls):>6} {cer_total(ls, 'trocr'):>7.1%} {cer_total(ls, 'pylaia'):>7.1%}  {n_susp}")

    ## 3. SIMULAÇÃO DA REVISÃO HUMANA (texto final = TrOCR; as linhas revistas ficam corrigidas)
    print("\n=== REVISÃO HUMANA: QUE LINHAS MANDAR REVER? (texto do TrOCR) ===")
    print(f"{'regra':<40} {'a rever':>8} {'CER aceites':>12} {'CER final':>10}")
    tem_conf = all(l["conf_trocr"] is not None for l in linhas)
    regras = [("nenhuma (tudo aceite)", lambda l: False)]
    if tem_conf:
        regras.append((f"confiança TrOCR < {LIMIAR}", lambda l: l["conf_trocr"] < LIMIAR))
    for d in (0.2, 0.3, 0.5):
        regras.append((f"PyLaia discorda > {d:.0%}", lambda l, d=d: l["dif"] > d))
        if tem_conf:
            regras.append((f"conf < {LIMIAR} OU discorda > {d:.0%}",
                           lambda l, d=d: l["conf_trocr"] < LIMIAR or l["dif"] > d))
    for nome_regra, regra in regras:
        n, c_aceites, c_final = simular(linhas, regra)
        print(f"{nome_regra:<40} {n:>4} ({n / len(linhas):>3.0%}) {c_aceites:>11.1%} {c_final:>10.1%}")
    print("   'CER aceites' = erro que fica nas linhas que ninguém revê (o que interessa baixar)")

    ## 4. GRAVAR
    os.makedirs(RESULTS, exist_ok=True)
    tsv = os.path.join(RESULTS, f"revisao_{args.conjunto}.tsv")
    with open(tsv, "w", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp, delimiter="\t")
        w.writerow(["ficheiro", "pagina", "tipo", "motivos", "cer_trocr", "cer_pylaia", "diferenca",
                    "conf_trocr", "conf_pylaia", "etiqueta", "trocr", "pylaia"])
        for l in sorted(linhas, key=lambda l: (not l["motivos"], -max(l["cer_trocr"], l["cer_pylaia"]))):
            w.writerow([l["ficheiro"], l["pagina"], l["tipo"], ",".join(l["motivos"]),
                        f"{l['cer_trocr']:.3f}", f"{l['cer_pylaia']:.3f}", f"{l['dif']:.3f}",
                        "" if l["conf_trocr"] is None else f"{l['conf_trocr']:.3f}",
                        "" if l["conf_pylaia"] is None else f"{l['conf_pylaia']:.3f}",
                        l["real_bruto"], l["trocr"], l["pylaia"]])

    pasta = os.path.join(RESULTS, f"revisao_{args.conjunto}")
    shutil.rmtree(pasta, ignore_errors=True)
    os.makedirs(os.path.join(pasta, "img"))
    for l in suspeitas:
        origem = os.path.join(LINHAS, l["ficheiro"])
        if os.path.exists(origem):
            shutil.copy2(origem, os.path.join(pasta, "img", l["ficheiro"]))
    pagina_html(suspeitas, pasta, args.conjunto)

    print(f"\n-> Tabela com todas as linhas: {tsv}")
    print(f"-> Página para rever as suspeitas (abre no browser): {os.path.join(pasta, 'index.html')}")
