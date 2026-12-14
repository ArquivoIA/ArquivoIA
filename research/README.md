# Research — HTR de registos paroquiais

Reconhecimento de texto manuscrito (HTR) em registos paroquiais portugueses (batismos, casamentos e óbitos). Compara dois modelos treinados com **os mesmos dados e o mesmo split**:

- **TrOCR** (baseline, Transformer), no ambiente `arquivoia`.
- **PyLaia** (CNN + BLSTM + CTC), no ambiente `pylaia`.

Combina depois os dois modelos. Resultados no teste (CER): TrOCR 13,48%, PyLaia 19,20%, combinado **12,19%**. Ver o [README do projeto](../README.md) e o [relatório](../docs/Relat%C3%B3rio_DL.pdf).

Tudo aqui foi feito para correr no **Windows (Anaconda Prompt)**, no servidor com GPU. Para usar os modelos já treinados não é preciso nada disto: basta a [API](../api/README.md).

## Estrutura

```text
research/
├── env/                     ambientes conda, com as versões fixadas
│   ├── arquivoia.yaml           env arquivoia (Python 3.12: TrOCR, Kraken, avaliação)
│   └── pylaia.yaml              env pylaia (Python 3.10: PyLaia, torch 1.13.1 + CUDA 11.7)
│
├── pipeline/                comum aos dois modelos (env arquivoia)
│   ├── paths.py                 TODOS os caminhos e a regra treino/val/teste
│   ├── limpeza_dados.py         1. organiza as páginas + data augmentation
│   ├── kraken_compat.py         Kraken que também funciona no Windows
│   ├── segmentation.py          2. páginas -> recortes das linhas + linhas.json
│   └── split.py                 3. páginas -> train / val / test (split.json)
│
├── train/
│   ├── trocr/    train.py  hp_search.py  predict.py  transcrever.py     (env arquivoia)
│   └── pylaia/   check_cuda.py  prepare_dataset.py  train.py  predict.py  ler_linhas.py   (env pylaia)
│
├── evaluation/   avaliar.py  graficos_trocr.py  revisao.py  pos_correcao.py  graficos_relatorio.py   (env arquivoia)
│
├── dataset/   (fora do git)  páginas originais: dataset/<Tipo>/<registo>/{images,labels}
├── data/      (fora do git)  tudo o que o pipeline gera
├── models/    (fora do git)  checkpoints; só o blla.pt (segmentação do Kraken) está no git
└── results/   (fora do git)  previsões, avaliacao_<conjunto>.json, combinacao.json e relatorio/ (gráficos)
```

O `limpeza-dados.ipynb` faz o mesmo que o `pipeline/limpeza_dados.py`, em versão notebook.

**Regras dos dados.** São garantidas pelo `conjunto()` do `pipeline/paths.py`:
- O split é feito **por página**, por isso as linhas de uma página nunca aparecem em dois conjuntos. É também estratificado por registo (livro).
- As **variações da augmentation entram só no treino**. A validação e o teste usam só as imagens originais.
- O `data/csv/split.json` é o **mesmo para os dois modelos**. Depois de o gerar, não o voltes a gerar a meio da comparação.

Para guardar os dados noutro disco: `set ARQUIVOIA_DATA=D:\arquivoia\data`.

## Correr tudo (Windows)

No Anaconda Prompt, corre estes comandos por ordem. Se um falhar, corrige o problema e continua a partir desse comando. As secções seguintes explicam cada passo.

```bat
cd C:\caminho\para\ArquivoIA\research

REM ---- 1. Dados (env arquivoia)
conda activate arquivoia
python pipeline\limpeza_dados.py
python pipeline\segmentation.py
python pipeline\split.py

REM ---- 2. TrOCR (env arquivoia)
python train\trocr\train.py
python train\trocr\predict.py test
python train\trocr\predict.py val

REM ---- 3. PyLaia (env pylaia)
conda activate pylaia
python train\pylaia\check_cuda.py
python train\pylaia\prepare_dataset.py --altura 64
python train\pylaia\train.py --recriar --workers 4
python train\pylaia\predict.py --conjunto test
python train\pylaia\predict.py --conjunto val

REM ---- 4. Comparar, combinar e rever (env arquivoia)
conda activate arquivoia
python evaluation\pos_correcao.py
python evaluation\avaliar.py trocr pylaia combinado
python evaluation\graficos_trocr.py
python evaluation\graficos_relatorio.py
python evaluation\revisao.py
```

- `train.py --recriar` apaga o treino anterior do PyLaia. Para retomar um treino interrompido usa `--continuar --workers 4`.
- `--workers 4` carrega as imagens em paralelo (cerca de 8x mais rápido). Se der erro no Windows, tira-o.
- `split.py` mantém o `split.json` que já existe: as páginas de val/test nunca mudam de conjunto, mesmo que a segmentação mude. `--novo` volta a sortear tudo (e obriga a retreinar os modelos).
- `pos_correcao.py` combina o TrOCR e o PyLaia (usa o PyLaia nas linhas em que o TrOCR inventa texto) e pode corrigir palavras com um léxico das labels de treino. Escolhe as regras na validação e só depois aplica ao teste; grava `results\predictions_combinado_<conjunto>.tsv` e `results\pos_correcao_test.tsv` com as linhas alteradas.
- `revisao.py` grava `results\revisao_test\index.html`: abre no browser para ver as linhas suspeitas com a imagem e o que cada modelo leu.
- Sempre que a segmentação mudar, repete tudo a partir de `segmentation.py --refazer` (os recortes, o split e os modelos dependem dela).
- `graficos_relatorio.py` grava os gráficos e as tabelas do relatório em `results\relatorio\` (as figuras principais estão copiadas em `docs/figuras/`).

## 1. Ambientes

Criar os ambientes (na pasta `research\`):

```bat
conda env create -f env\arquivoia.yaml
conda env create -f env\pylaia.yaml
```

Os yaml têm as versões exatas usadas no treino, por isso os ambientes ficam iguais aos do servidor.

São precisos dois ambientes porque o PyLaia 1.1.2 só funciona com Python 3.10 e torch 1.13. O TrOCR e o Kraken usam versões mais recentes.

## 2. Dados de entrada

Copia as páginas para `dataset\`:

```text
dataset/
├── Batismos/
│   └── <registo>/          ex: podentes-1910
│       ├── images/         .jpg / .jpeg / .png
│       └── labels/         .txt (mesmo nome da imagem)
├── Casamentos/<registo>/...
└── Obitos/<registo>/...
```

- Cada label tem o mesmo nome que a sua imagem (`podentes-001.jpg` ↔ `podentes-001.txt`). Também é aceite `xxx-image-001.jpg` ↔ `xxx-label-001.txt`.
- Formato de cada linha da label: `margem esquerda <TAB> corpo <TAB> margem direita`. Os campos vazios contam: uma linha só com nota de margem não é uma linha do corpo.

## 3. Pipeline (Anaconda Prompt, na pasta `research\`)

```bat
conda activate arquivoia
python pipeline\limpeza_dados.py      &REM data\dataset_processed\ + augmentation
python pipeline\segmentation.py       &REM data\linhas\ + data\csv\linhas.json  (~15 s/página na 1.ª vez)
python pipeline\split.py              &REM data\csv\split.json
```

O `segmentation.py` guarda as caixas do Kraken em `data\seg_cache\`, por isso voltar a correr demora segundos. Usa `--refazer` para segmentar tudo de novo. No fim, o script lista as páginas que não conseguiu alinhar com a label.

## 4. TrOCR (env arquivoia)

```bat
python train\trocr\hp_search.py       &REM opcional: Optuna (copiar os melhores valores para o train.py)
python train\trocr\train.py           &REM -> models\trocr-final\
python train\trocr\predict.py test    &REM -> results\predictions_trocr_test.tsv
```

`python train\trocr\transcrever.py pagina.jpg` transcreve uma página nova para `outputs\`.

## 5. PyLaia (env pylaia)

```bat
conda activate pylaia
python train\pylaia\check_cuda.py
python train\pylaia\prepare_dataset.py                &REM altura 128 px (por omissão)
python train\pylaia\prepare_dataset.py --altura 64    &REM outra altura: reconverte tudo
```

O `prepare_dataset.py` gera tudo o que o PyLaia precisa em `data\pylaia\`:

| Ficheiro | Conteúdo |
|---|---|
| `images\<id>.png` | cada linha em tons de cinzento, com altura fixa e a proporção mantida |
| `syms.txt` | `<ctc> 0`, `<space> 1` e um símbolo por linha |
| `train.txt` | `<id> s í m b o l o s`, com as variações da augmentation |
| `val.txt`, `test.txt` | só as imagens originais |
| `val_ids.txt`, `test_ids.txt` | lista de ids para o `pylaia-htr-decode-ctc` |
| `info.json` | a altura usada, o nº de símbolos e o nº de linhas e páginas de cada conjunto |

- O `<id>` é o nome do recorte sem extensão (ex: `p21_corpo_l00`).
- Ao PyLaia passa-se `data\pylaia\images` como `img_dirs` e a mesma altura em `--fixed_input_height`.
- Só converte as imagens novas ou alteradas, por isso voltar a correr é rápido. Usa `--refazer` para converter todas.
- Apaga de `images\` as linhas que já não estão em nenhum conjunto.
- Ignora, com aviso, as linhas com imagem em falta ou corrompida, transcrição vazia, id duplicado ou imagem estreita demais para o texto.

### Treino

```bat
python train\pylaia\train.py                         &REM experiência "base", 1 GPU
python train\pylaia\train.py --nome lr1e3 --lr 0.001  &REM outra experiência
python train\pylaia\train.py --continuar             &REM retoma do último checkpoint
python train\pylaia\train.py --recriar               &REM apaga a experiência e começa de novo
```

- O script cria o modelo (`pylaia-htr-create-model`) com a altura do `info.json` e treina-o (`pylaia-htr-train-ctc`) com early stopping no `va_cer`.
- Opções: `--gpus`, `--batch`, `--lr`, `--epocas`, `--paciencia`, `--rnn-units`, `--rnn-layers` e `--sem-augment`.
- Começa sempre com `--gpus 1`. No Windows, o treino com várias GPUs pode não funcionar.
- Cada experiência fica em `models\pylaia\<nome>\`:
  - `create_model.yaml` e `train.yaml`: a configuração completa usada.
  - `experiment\`: os checkpoints e o `metrics.csv`, com as métricas de cada época.
  - Os logs do PyLaia.
  - `resumo.json`: o melhor `va_cer`, a época em que foi atingido, o tempo de treino e a memória máxima de cada GPU.
- Antes de treinar, o script pergunta ao PyLaia (`--print_config`) que opções esta versão aceita. As que não existirem são ignoradas com um aviso.

### Inferência

```bat
python train\pylaia\predict.py                          &REM experiência "base", conjunto de teste
python train\pylaia\predict.py --nome lr1e3 --conjunto val
python train\pylaia\predict.py --checkpoint models\pylaia\base\experiment\xxx.ckpt
```

- Usa por omissão o checkpoint da época com melhor `va_cer`, lido do `metrics.csv` do treino.
- Descodifica com o `pylaia-htr-decode-ctc` e grava `results\predictions_pylaia_<conjunto>.tsv`, no mesmo formato do TrOCR, com a confiança de cada linha.
- Guarda também a saída original do PyLaia em `results\pylaia_<conjunto>_raw.txt`.
- Mostra um CER/WER rápido, o tempo de inferência e a memória GPU máxima. Estes valores ficam também em `models\pylaia\<nome>\predict_<conjunto>.json`.

## 6. Comparar (env arquivoia)

```bat
conda activate arquivoia
python evaluation\avaliar.py trocr pylaia
```

Antes de calcular, normaliza o texto real e as previsões da mesma forma: acentos em NFC e espaços simples. Mostra o CER e o WER (global, corpo e margem), as piores linhas de cada modelo e uma tabela de comparação. Os resultados ficam em `results\avaliacao_test.json`.

## Augmentation

| Sufixo | Alteração |
|---|---|
| `_1_1` | mais escura (brilho −50) |
| `_1_2` | mais clara (brilho +50) |
| `_2_1` | menos contraste (×0.5) |
| `_2_2` | mais contraste (×1.5) |
