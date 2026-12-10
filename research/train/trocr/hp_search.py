
# Busca de hiperparâmetros do TrOCR (env arquivoia).  pip install optuna
# Uso, na pasta research/:  python train/trocr/hp_search.py

import os
import torch
import optuna

from transformers import (
    EarlyStoppingCallback,
    VisionEncoderDecoderModel,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    default_data_collator,
)

from train import (  # train/trocr/train.py
    BASE,
    tok,
    processor,
    metricas,
    Linhas,
    train_items,
    val_items,
    MODELOS,
)


# --------------------------------------------------
# 1. Verificação dos dados
# --------------------------------------------------

print("\n========== VERIFICAÇÃO DOS DADOS ==========")

print("train_items:", len(train_items))
print("val_items:", len(val_items))

if len(train_items) == 0:
    raise ValueError(
        "train_items está vazio! Verifica o carregamento dos dados no train/trocr/train.py."
    )

if len(val_items) == 0:
    raise ValueError(
        "val_items está vazio! Verifica a divisão treino/validação no train/trocr/train.py."
    )


# Criar datasets
dataset_train = Linhas(train_items, treino=True)
dataset_val = Linhas(val_items, treino=False)

print("Dataset treino:", len(dataset_train))
print("Dataset validação:", len(dataset_val))

if len(dataset_train) == 0:
    raise ValueError("O dataset de treino Linhas está vazio!")

if len(dataset_val) == 0:
    raise ValueError("O dataset de validação Linhas está vazio!")


# --------------------------------------------------
# 2. Inicialização do modelo
# --------------------------------------------------

def model_init(trial=None):

    model = VisionEncoderDecoderModel.from_pretrained(BASE)

    model.config.decoder_start_token_id = tok.cls_token_id
    model.config.pad_token_id = tok.pad_token_id
    model.config.eos_token_id = tok.sep_token_id

    model.generation_config.decoder_start_token_id = tok.cls_token_id
    model.generation_config.max_new_tokens = 128

    return model


# --------------------------------------------------
# 3. Espaço de pesquisa dos hiperparâmetros
# --------------------------------------------------

def hp_space(trial):

    return {
        "learning_rate": trial.suggest_float(
            "learning_rate",
            1e-5,
            1e-4,
            log=True
        ),

        "per_device_train_batch_size": trial.suggest_categorical(
            "per_device_train_batch_size",
            [8, 16, 32]
        ),

        "warmup_ratio": trial.suggest_float(
            "warmup_ratio",
            0.0,
            0.15
        ),

        "weight_decay": trial.suggest_float(
            "weight_decay",
            0.0,
            0.1
        ),

        "label_smoothing_factor": trial.suggest_float(
            "label_smoothing_factor",
            0.0,
            0.1
        ),
    }


# --------------------------------------------------
# 4. Argumentos de treino
# --------------------------------------------------

if __name__ == "__main__":

    os.makedirs(
        os.path.join(MODELOS, "hp_search"),
        exist_ok=True
    )

    args = Seq2SeqTrainingArguments(

        output_dir=os.path.join(MODELOS, "hp_search"),

        num_train_epochs=8,

        per_device_eval_batch_size=16,

        eval_strategy="epoch",

        save_strategy="epoch",

        save_total_limit=1,

        load_best_model_at_end=True,

        metric_for_best_model="eval_cer",

        greater_is_better=False,

        predict_with_generate=True,

        bf16=torch.cuda.is_available()
             and torch.cuda.is_bf16_supported(),

        report_to="none",

        dataloader_num_workers=0,

        remove_unused_columns=False,

    )


    # --------------------------------------------------
    # 5. Criação do Trainer
    # --------------------------------------------------

    trainer = Seq2SeqTrainer(

        model_init=model_init,

        args=args,

        data_collator=default_data_collator,

        compute_metrics=metricas,

        train_dataset=dataset_train,

        eval_dataset=dataset_val,

        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=2
            )
        ],

    )


    # --------------------------------------------------
    # 6. Hyperparameter Search com Optuna
    # --------------------------------------------------

    print("\n========== INICIAR HYPERPARAMETER SEARCH ==========\n")

    best = trainer.hyperparameter_search(

        direction="minimize",

        backend="optuna",

        hp_space=hp_space,

        n_trials=15,

        compute_objective=lambda metrics: metrics["eval_cer"],

    )


    # --------------------------------------------------
    # 7. Resultados
    # --------------------------------------------------

    print("\n========== MELHORES HIPERPARÂMETROS ==========\n")

    print("Melhor resultado:")
    print(best)

    print("\nMelhor CER:")
    print(best.objective)

    print("\nMelhores parâmetros:")
    for nome, valor in best.hyperparameters.items():
        print(f"{nome}: {valor}")
