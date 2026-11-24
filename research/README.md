# Research — Processamento de Dados

O notebook [`limpeza-dados.ipynb`](limpeza-dados.ipynb) prepara o dataset de registos paroquiais (batismos, casamentos e óbitos) para o treino:

1. **Organização**: junta as imagens e labels de todos os registos numa só pasta, com nomes sequenciais (`image_N.jpg` / `label_N.txt`), e gera um CSV de mapeamento.
2. **Data augmentation**: cria 4 variações de brilho e contraste de cada imagem, com a label correspondente.

## Pré-requisitos

- [Anaconda](https://www.anaconda.com/download) ou Miniconda instalado
- VS Code com as extensões **Python** e **Jupyter** (ou usa o Jupyter Lab)

## 1. Criar o ambiente

Dentro da pasta `research/`:

```bash
conda env create -f env.yaml
```

Isto cria um ambiente chamado `arquivoia` com tudo o que o notebook precisa. Só é preciso fazê-lo uma vez.

Se o `env.yaml` for alterado mais tarde, atualiza o ambiente com:

```bash
conda env update -f env.yaml --prune
```

## 2. Colocar os dados

A pasta `data/` não está no git, por isso tens de copiar os dados à mão para esta estrutura:

```
research/data/dataset/
├── Batismos/
│   └── <registo>/          ex: podentes-1910
│       ├── images/         .jpg / .jpeg / .png
│       └── labels/         .txt (mesmo nome da imagem)
├── Casamentos/
│   └── <registo>/...
└── Óbitos/
    └── <registo>/...
```

- Cada label tem de ter o mesmo nome que a sua imagem (`podentes-001.jpg` ↔ `podentes-001.txt`). O padrão `xxx-image-001.jpg` ↔ `xxx-label-001.txt` também é aceite.
- Para acrescentar um registo novo, basta criar a pasta dentro do tipo certo, com as subpastas `images/` e `labels/`.

## 3. Correr o notebook

### No VS Code

1. Abre `limpeza-dados.ipynb`.
2. Clica em **Select Kernel** (canto superior direito) → **Python Environments** → `arquivoia`.
3. Clica em **Run All**.

### No Jupyter Lab

```bash
conda activate arquivoia
jupyter lab
```

Abre `limpeza-dados.ipynb` e escolhe **Run → Run All Cells**.

> As células têm de correr por ordem, porque a primeira define as pastas usadas pelas restantes.

## 4. Resultado

| Caminho | Conteúdo |
|---|---|
| `data/dataset_formated/images/` | `image_1.jpg`, `image_2.jpg`, … e as variações `image_1_1_1.jpg`, … |
| `data/dataset_formated/labels/` | `label_1.txt`, `label_2.txt`, … e as variações `label_1_1_1.txt`, … |
| `data/csv/mapping.csv` | Correspondência `image` ↔ `annotation_image` |

A numeração é contínua entre os tipos, pela ordem **batismos → casamentos → óbitos**.

As variações da augmentation são estas:

| Sufixo | Alteração |
|---|---|
| `_1_1` | mais escura (brilho −50) |
| `_1_2` | mais clara (brilho +50) |
| `_2_1` | menos contraste (×0.5) |
| `_2_2` | mais contraste (×1.5) |

## Notas

- **A célula de organização apaga tudo o que está em `dataset_formated/images` e `dataset_formated/labels`** antes de copiar os ficheiros. Assim, correr o notebook de novo dá sempre um resultado limpo.
- Pode aparecer o aviso `⚠️ sem label: ...`. Quer dizer que há uma imagem sem `.txt` correspondente: verifica os nomes na pasta `labels/` desse registo.
- As imagens `.png` são convertidas e guardadas como `.jpg`.
