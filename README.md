# ArquivoIA

> Projeto desenvolvido para a unidade curricular de **Aprendizagem Profunda**, do **3.º ano da Licenciatura de ITM**.

Transcrição automática (HTR, *Handwritten Text Recognition*) de **registos paroquiais portugueses manuscritos**: batismos, casamentos e óbitos.

O sistema recebe a digitalização de uma página e:
1. encontra as linhas de texto;
2. separa o corpo do registo das notas de margem;
3. lê cada linha com redes neuronais;
4. assinala as linhas em que tem pouca confiança, para serem revistas por uma pessoa.

📄 **Relatório completo:** [Relatório_DL.pdf](docs/Relat%C3%B3rio_DL.pdf)

---

## Resultados

No conjunto de teste: 321 linhas de páginas que os modelos nunca viram no treino.

| Modelo | CER | WER | CER corpo | CER margem |
|---|---|---|---|---|
| TrOCR (Transformer) | 13,48% | 29,73% | 10,98% | 64,79% |
| PyLaia (CNN + BLSTM + CTC) | 19,20% | 45,73% | 17,17% | 61,09% |
| **TrOCR + PyLaia combinados** | **12,19%** | **28,20%** | **10,36%** | **49,82%** |

CER e WER são a percentagem de caracteres e de palavras erradas. Quanto menor, melhor.

- **Segmentação:** a melhoria da segmentação baixou o CER de 22,15% para 15,63%:
  - regras verticais do papel;
  - coluna do corpo calculada localmente;
  - máscara do polígono de cada linha.
- **Combinação:** juntar os dois modelos baixou o CER para 12,19%.
- **Revisão humana:** se uma pessoa rever as 20% de linhas com menor confiança, o erro restante desce para cerca de 8,5%.

<p align="center">
  <img src="docs/figuras/7_evolucao.png" width="48%">
  <img src="docs/figuras/2_metricas.png" width="48%">
</p>
<p align="center">
  <img src="docs/figuras/6_trocr_vs_pylaia.png" width="48%">
  <img src="docs/figuras/5_revisao.png" width="48%">
</p>

---

## Como funciona

```text
 página digitalizada
        │
        ▼
 ┌──────────────────────┐   Kraken (blla) + regras verticais (OpenCV)
 │ 1. Segmentação       │   → linhas do corpo, margem esquerda e margem direita
 └──────────────────────┘
        │  recorte de cada linha (máscara do polígono)
        ▼
 ┌──────────────┐  ┌──────────────┐
 │ 2a. TrOCR    │  │ 2b. PyLaia   │   dois modelos treinados com os mesmos dados
 └──────────────┘  └──────────────┘
        │                 │
        ▼                 ▼
 ┌──────────────────────────────┐    escolhe o modelo por linha
 │ 3. Combinação                │    (o TrOCR às vezes "inventa" texto)
 └──────────────────────────────┘    e funde palavras com um léxico
        │
        ▼
 texto + confiança por linha  →  linhas com confiança < 0,8 marcadas "a rever"
```

## Estrutura do repositório

| Pasta | O que tem | README |
|---|---|---|
| [`research/`](research/) | dados, segmentação, treino e avaliação dos modelos, gráficos do relatório | [research/README.md](research/README.md) |
| [`api/`](api/) | API REST (Flask + Swagger) que serve os modelos treinados, com Docker | [api/README.md](api/README.md) |
| [`dashboard/`](dashboard/) | interface web para testar os modelos: carregar uma página e ver a transcrição | [dashboard/README.md](dashboard/README.md) |
| [`docs/`](docs/) | relatório e figuras | |

Os dados (páginas e transcrições) e os modelos treinados **não estão no git**, porque são grandes e os dados não são públicos.

## Experimentar (início rápido)

Precisas de [Docker](https://www.docker.com/products/docker-desktop/) e do ficheiro com os modelos treinados, `arquivoia-modelos.zip`.

```bash
# 1. modelos: descomprimir o zip em api/modelos/
#    (fica api/modelos/arquivoia-modelos/manifest.json)

# 2. configuração
cd api
cp .env.example .env          # Windows: copy .env.example .env

# 3. arrancar a API (a primeira construção da imagem demora alguns minutos)
docker compose up -d --build
```

- **API / Swagger:** http://localhost:5050/docs. A porta está no `api/.env`.
- **Dashboard:** abrir `dashboard/index.html` no browser, arrastar uma página e carregar em *Transcrever*.

Em CPU, cada página demora cerca de 1 minuto. O primeiro pedido demora mais, porque carrega os modelos.

## Tecnologias

- **Segmentação:** Kraken 6 (blla) e OpenCV.
- **Modelos:**
  - TrOCR (`microsoft/trocr-base-handwritten`, *fine-tuned*, Hugging Face Transformers);
  - PyLaia 1.1.2 (CRNN + CTC).
- **Treino:** PyTorch, Optuna (hiperparâmetros), 4× NVIDIA L40S.
- **API:** Flask, flask-smorest (OpenAPI / Swagger), gunicorn e Docker.
- **Dashboard:** HTML, CSS e JavaScript, sem dependências.

## Autores

Projeto da unidade curricular de **Aprendizagem Profunda**, Escola Superior de Tecnologias de Abrantes, Universidade Politécnica de Tomar, dezembro de 2026.

| Nome | N.º |
|---|---|
| André Montoito | 81993 |
| Beatriz Gomes | 81981 |
| João Matos | 81980 |
| João Matias | 81983 |

**Orientadora:** Prof.ª Sandra Jardim
