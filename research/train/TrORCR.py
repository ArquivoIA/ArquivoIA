# train/treinar.py
import json, torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T
import jiwer
from transformers import (TrOCRProcessor, VisionEncoderDecoderModel,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments, default_data_collator)

BASE = "microsoft/trocr-base-handwritten"
processor = TrOCRProcessor.from_pretrained(BASE)
model = VisionEncoderDecoderModel.from_pretrained(BASE)
tok = processor.tokenizer
model.config.decoder_start_token_id = tok.cls_token_id
model.config.pad_token_id = tok.pad_token_id
model.config.eos_token_id = tok.sep_token_id
model.generation_config.decoder_start_token_id = tok.cls_token_id
model.generation_config.max_new_tokens = 128

split = json.load(open("../data/csv/split.json"))
linhas = json.load(open("../data/csv/linhas.json", encoding="utf-8"))

def conjunto(nome, com_aug):
    return [l for l in linhas if l["pagina"] in split[nome] and (com_aug or l["variante"] == "")]

aug = T.Compose([T.RandomRotation(2, fill=255), T.RandomApply([T.GaussianBlur(3)], p=0.3)])

class Linhas(Dataset):
    def __init__(self, itens, treino): self.itens, self.treino = itens, treino
    def __len__(self): return len(self.itens)
    def __getitem__(self, i):
        it = self.itens[i]
        img = Image.open(f"../data/linhas/{it['ficheiro']}").convert("RGB")
        if self.treino:
            img = aug(img)
        pv = processor(images=img, return_tensors="pt").pixel_values[0]
        ids = tok(it["texto"], max_length=128, truncation=True, padding="max_length").input_ids
        ids = [t if t != tok.pad_token_id else -100 for t in ids]
        return {"pixel_values": pv, "labels": torch.tensor(ids)}

def metricas(pred):
    lab = pred.label_ids
    lab[lab == -100] = tok.pad_token_id
    p = processor.batch_decode(pred.predictions, skip_special_tokens=True)
    r = processor.batch_decode(lab, skip_special_tokens=True)
    return {"cer": jiwer.cer(r, p)}

args = Seq2SeqTrainingArguments(
    output_dir="models/trocr", per_device_train_batch_size=4, per_device_eval_batch_size=4,
    num_train_epochs=15, learning_rate=5e-5, eval_strategy="epoch", save_strategy="epoch",
    load_best_model_at_end=True, metric_for_best_model="cer", greater_is_better=False,
    predict_with_generate=True, save_total_limit=2, logging_steps=20, report_to="none",
)
trainer = Seq2SeqTrainer(
    model=model, args=args, data_collator=default_data_collator, compute_metrics=metricas,
    train_dataset=Linhas(conjunto("train", True), treino=True),
    eval_dataset=Linhas(conjunto("val", False), treino=False),
)
trainer.train()
trainer.save_model("models/trocr-final")
processor.save_pretrained("models/trocr-final")