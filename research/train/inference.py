# train/inferencia.py
import os
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

## caminhos a partir da pasta research/, para funcionar quer corras de research/ quer de train/
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELO = os.path.join(RAIZ, "models", "trocr-final")

## GPU NVIDIA (Windows/Linux) -> GPU Apple (Mac) -> CPU
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
processor = TrOCRProcessor.from_pretrained(MODELO)
model = VisionEncoderDecoderModel.from_pretrained(MODELO).to(device).eval()

@torch.no_grad()
def ler_linha(img):
    pv = processor(images=img, return_tensors="pt").pixel_values.to(device)
    out = model.generate(pv, max_new_tokens=128, output_scores=True, return_dict_in_generate=True)
    texto = processor.batch_decode(out.sequences, skip_special_tokens=True)[0]
    scores = model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
    return texto, scores[0].exp().mean().item()   # confiança entre 0 e 1
