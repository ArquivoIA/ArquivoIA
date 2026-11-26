# tests/avaliar.py
# Avalia o modelo treinado nas linhas de TESTE (só originais, sem augmentation).
# Mostra o CER do corpo e da margem, se a confiança separa bem as linhas boas das más,
# e as piores linhas. Guarda tudo em data/csv/avaliacao.json.
import os, sys, json
import jiwer
from PIL import Image
## o modelo e o ler_linha estão em train/inference.py
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train"))
from inference import ler_linha, RAIZ

LIMIAR = 0.8  # abaixo disto a linha vai para revisão humana

with open(os.path.join(RAIZ, "data", "csv", "split.json"), encoding="utf-8") as fp:
    split = json.load(fp)
with open(os.path.join(RAIZ, "data", "csv", "linhas.json"), encoding="utf-8") as fp:
    linhas = json.load(fp)
teste = [l for l in linhas if l["pagina"] in split["test"] and l["variante"] == ""]
if not teste:
    raise SystemExit("Nenhuma linha de teste: corre o split.py e o segmentation.py primeiro.")

## LER CADA LINHA DE TESTE
resultados = []
for k, l in enumerate(teste, 1):
    img = Image.open(os.path.join(RAIZ, "data", "linhas", l["ficheiro"])).convert("RGB")
    previsto, conf = ler_linha(img)
    resultados.append({**l, "tipo": l.get("tipo", "corpo"), "previsto": previsto,
                       "confianca": round(conf, 3), "cer": round(jiwer.cer(l["texto"], previsto), 3)})
    print(f"\r{k}/{len(teste)} linhas lidas", end="")
print()

def cer(itens):
    return jiwer.cer([r["texto"] for r in itens], [r["previsto"] for r in itens]) if itens else float("nan")

## CER GLOBAL E POR TIPO
print(f"\nPáginas de teste: {split['test']}")
print(f"CER global: {cer(resultados):.1%}  ({len(resultados)} linhas)")
for tipo in ["corpo", "margem"]:
    itens = [r for r in resultados if r["tipo"] == tipo]
    if itens:
        wer = jiwer.wer([r["texto"] for r in itens], [r["previsto"] for r in itens])
        print(f"  {tipo:<7} CER {cer(itens):.1%} | WER {wer:.1%}  ({len(itens)} linhas)")

## A CONFIANÇA SERVE PARA VERIFICAR? (as linhas marcadas para rever devem ter CER maior)
baixa = [r for r in resultados if r["confianca"] < LIMIAR]
alta = [r for r in resultados if r["confianca"] >= LIMIAR]
print(f"\nLimiar de confiança {LIMIAR}:")
print(f"  para rever: {len(baixa)} linhas, CER {cer(baixa):.1%}")
print(f"  aceites:    {len(alta)} linhas, CER {cer(alta):.1%}")

## AS PIORES LINHAS
print("\n10 piores linhas:")
for r in sorted(resultados, key=lambda r: -r["cer"])[:10]:
    print(f"  [{r['ficheiro']}] CER {r['cer']:.0%} conf {r['confianca']:.2f}")
    print(f"     real:     {r['texto']}")
    print(f"     previsto: {r['previsto']}")

saida = os.path.join(RAIZ, "data", "csv", "avaliacao.json")
with open(saida, "w", encoding="utf-8") as fp:
    json.dump(resultados, fp, ensure_ascii=False, indent=1)
print(f"\nResultados guardados em {saida}")
