# Inferência do TrOCR (env arquivoia).
# Uso, na pasta research/:  python train/trocr/predict.py [test|val]
#   -> lê as linhas do conjunto (só originais), mostra CER/WER e guarda as previsões em
#      results/predictions_trocr_<conjunto>.tsv (para o evaluation/avaliar.py comparar com o PyLaia)
import os
import sys
import csv
import time
import torch
from PIL import Image
import jiwer
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from pipeline.paths import LINHAS, TROCR_FINAL as MODELO, RESULTS, predictions_path, conjunto

# Detetar dispositivo (GPU L40S se disponível, senão CPU)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"-> A carregar o modelo de: {MODELO}")
print(f"-> A usar o dispositivo: {device.upper()}")

processor = TrOCRProcessor.from_pretrained(MODELO)
model = VisionEncoderDecoderModel.from_pretrained(MODELO).to(device).eval()


@torch.no_grad()
def ler_linha(img):
    """Devolve (texto, confiança). A confiança é a probabilidade média por token
    (exp da média dos log-probs): perto de 1 = o modelo está seguro."""
    pv = processor(images=img, return_tensors="pt").pixel_values.to(device)
    out = model.generate(pv, max_new_tokens=128, output_scores=True, return_dict_in_generate=True)
    texto = processor.batch_decode(out.sequences, skip_special_tokens=True)[0]
    # Não uso model.compute_transition_scores: no VisionEncoderDecoder falha
    # ('VisionEncoderDecoderConfig' object has no attribute 'vocab_size').
    if getattr(out, "sequences_scores", None) is not None:
        # beam search: o score já é a média dos log-probs da sequência escolhida
        return texto, float(torch.exp(out.sequences_scores[0]))
    if not out.scores:
        return texto, 0.0
    logits = torch.stack(out.scores, dim=1)[0]               # (passos, vocab)
    tokens = out.sequences[0, -logits.shape[0]:]             # tokens gerados em cada passo
    logp = torch.log_softmax(logits.float(), dim=-1).gather(1, tokens[:, None]).squeeze(1)
    logp = logp[torch.isfinite(logp)]
    conf = float(torch.exp(logp.mean())) if len(logp) else 0.0
    return texto, conf


if __name__ == "__main__":
    nome = sys.argv[1] if len(sys.argv) > 1 else "test"
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  ## consola do Windows

    # Só as imagens originais (o conjunto() nunca devolve variações fora do treino)
    itens = conjunto(nome)

    if len(itens) == 0:
        print(f"⚠️ AVISO: Não foram encontradas linhas para o conjunto '{nome}'. Verifica o split.json.")
        sys.exit(1)

    print(f"\n=== A AVALIAR {len(itens)} LINHAS DO CONJUNTO '{nome}' ===\n")

    reais, previstos, linhas_tsv = [], [], []
    t0 = time.time()

    for idx, item in enumerate(itens):
        caminho_img = os.path.join(LINHAS, item["ficheiro"])
        if not os.path.exists(caminho_img):
            print(f"⚠️ Imagem não encontrada: {item['ficheiro']}")
            continue

        img = Image.open(caminho_img).convert("RGB")
        texto_pred, conf = ler_linha(img)
        texto_real = item["texto"]

        reais.append(texto_real)
        previstos.append(texto_pred)
        linhas_tsv.append((item["ficheiro"], texto_pred, f"{conf:.4f}"))

        print(f"[{idx+1}/{len(itens)}] Ficheiro: {item['ficheiro']}  (conf {conf:.2f})")
        print(f"  Real:     {texto_real}")
        print(f"  Previsto: {texto_pred}\n")

    segundos = time.time() - t0

    os.makedirs(RESULTS, exist_ok=True)
    saida = predictions_path("trocr", nome)
    with open(saida, "w", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp, delimiter="\t", quoting=csv.QUOTE_MINIMAL)
        w.writerow(["ficheiro", "previsto", "confianca"])
        w.writerows(linhas_tsv)

    # Cálculo das métricas globais de avaliação
    if len(reais) > 0:
        cer_final = jiwer.cer(reais, previstos)
        wer_final = jiwer.wer(reais, previstos)

        print("==========================================")
        print("             RESULTADOS FINAIS            ")
        print("==========================================")
        print(f"📊 Character Error Rate (CER): {cer_final:.4f} ({cer_final*100:.2f}%)")
        print(f"📊 Word Error Rate (WER):      {wer_final:.4f} ({wer_final*100:.2f}%)")
        print(f"⏱️  Inferência: {segundos:.1f}s ({segundos / len(reais) * 1000:.0f} ms/linha)")
        print("==========================================")
    print(f"-> Previsões guardadas em {saida}")
