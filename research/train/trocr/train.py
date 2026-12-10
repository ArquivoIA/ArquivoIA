# Treino do TrOCR (env arquivoia).  Uso, na pasta research/:  python train/trocr/train.py
import os, sys, torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T
import jiwer
import numpy as np
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from pipeline.paths import LINHAS, MODELS as MODELOS, TROCR_MODEL, TROCR_FINAL, conjunto

BASE = "microsoft/trocr-base-handwritten"
processor = TrOCRProcessor.from_pretrained(BASE)
model = VisionEncoderDecoderModel.from_pretrained(BASE)
tok = processor.tokenizer
model.config.decoder_start_token_id = tok.cls_token_id
model.config.pad_token_id = tok.pad_token_id
model.config.eos_token_id = tok.sep_token_id
model.generation_config.decoder_start_token_id = tok.cls_token_id
model.generation_config.max_new_tokens = 128

## treino com as variações da augmentation; validação só com as imagens originais
train_items = conjunto("train", com_aug=True)
val_items = conjunto("val")

aug = T.Compose([T.RandomRotation(2, fill=255), T.RandomApply([T.GaussianBlur(3)], p=0.3)])

class Linhas(Dataset):
    def __init__(self, itens, treino): self.itens, self.treino = itens, treino
    def __len__(self): return len(self.itens)
    def __getitem__(self, i):
        it = self.itens[i]
        img = Image.open(os.path.join(LINHAS, it["ficheiro"])).convert("RGB")
        if self.treino:
            img = aug(img)
        pv = processor(images=img, return_tensors="pt").pixel_values[0]
        ids = tok(it["texto"], max_length=128, truncation=True, padding="max_length").input_ids
        ids = [t if t != tok.pad_token_id else -100 for t in ids]
        return {"pixel_values": pv, "labels": torch.tensor(ids)}

def collator_trocr(features):
    pixel_values = torch.stack([
        f["pixel_values"] for f in features
    ])

    labels = torch.stack([
        f["labels"] for f in features
    ])

    decoder_input_ids = model.prepare_decoder_input_ids_from_labels(
        labels=labels
    )

    return {
        "pixel_values": pixel_values,
        "labels": labels,
        "decoder_input_ids": decoder_input_ids
    }

def metricas(pred):
    lab = pred.label_ids
    lab[lab == -100] = tok.pad_token_id
    preds = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
    preds = np.where(preds < 0, tok.pad_token_id, preds)
    p = processor.batch_decode(preds, skip_special_tokens=True)
    r = processor.batch_decode(lab, skip_special_tokens=True)
    return {"eval_cer": jiwer.cer(r, p)}

if __name__ == "__main__":
    args = Seq2SeqTrainingArguments(
        output_dir=TROCR_MODEL,

        # Melhores hiperparâmetros encontrados pelo Optuna
        learning_rate=1.2938448425562637e-05,
        per_device_train_batch_size=16,
        warmup_ratio=0.14102858813373798,
        weight_decay=0.005883845700837698,
        label_smoothing_factor=0.03088571202689956,

        # Restantes configurações do treino
        per_device_eval_batch_size=16,
        num_train_epochs=30,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_cer",
        greater_is_better=False,
        predict_with_generate=True,
        save_total_limit=2,
        logging_steps=5,
        report_to="none",
        dataloader_num_workers=0,
        bf16=True,
        ddp_find_unused_parameters=False,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        data_collator=collator_trocr,
        compute_metrics=metricas,
        train_dataset=Linhas(train_items, treino=True),
        eval_dataset=Linhas(val_items, treino=False),
    )

    trainer.train()

    # Guarda o modelo apenas no processo principal (GPU 0) para evitar corrupção de ficheiros
    if trainer.is_world_process_zero():
        final_dir = TROCR_FINAL
        trainer.save_model(final_dir)
        processor.save_pretrained(final_dir)
        print(f"-> Treino concluído e guardado em: {final_dir}")