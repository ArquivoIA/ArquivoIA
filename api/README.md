# API — ArquivoIA

API REST (Flask + flask-smorest) que recebe a imagem de uma página manuscrita e devolve a transcrição, linha a linha, com a confiança de cada linha.

- Documentação interativa (Swagger): `/docs`
- ReDoc: `/redoc`
- A página inicial `/` abre o Swagger.

Para testar sem escrever código, usa o [dashboard](../dashboard/README.md).

## 1. Modelos

Os modelos treinados **não estão no git**. Vêm no ficheiro `arquivoia-modelos.zip`, gerado no `research/`. Descomprime-o em `api/modelos/`:

```text
api/modelos/arquivoia-modelos/
├── manifest.json        origem, pré-processamento e métricas de cada modelo
├── combinacao.json      regras da combinação TrOCR + PyLaia
├── segmentacao/blla.pt  modelo de segmentação do Kraken
├── trocr/               TrOCR (formato Hugging Face)
└── pylaia/              model, modelo.ckpt, syms.txt
```

Para usar outra pasta, define `ARQUIVOIA_MODELOS` com o caminho para `arquivoia-modelos`.

## 2. Correr com Docker (recomendado)

A imagem já tem tudo:
- a API em Python 3.12, com o TrOCR e o Kraken;
- o PyLaia, num ambiente Python 3.10 à parte.

Os modelos não entram na imagem: são montados a partir de `api/modelos/arquivoia-modelos`.

**Primeira vez:** cria o ficheiro de configuração.

```bash
cd api
cp .env.example .env            # Windows: copy .env.example .env
```

O `.env` é lido automaticamente pelo `docker compose`:

| Variável | Por omissão | O que é |
|---|---|---|
| `API_PORTA` | `5050` | porta no teu computador (no macOS a 5000 está ocupada pelo AirPlay) |
| `MODELOS_DIR` | `./modelos/arquivoia-modelos` | pasta dos modelos descomprimidos |

**Arrancar** (na pasta `api/`):

```bash
docker compose up -d --build     # a 1.ª construção demora alguns minutos
docker compose logs -f           # ver os logs
docker compose down              # parar
```

A API fica em **http://localhost:5050**.

**Com GPU NVIDIA:** precisa do Docker Desktop com WSL2, ou de Linux com o nvidia-container-toolkit.

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

**Imagem só com o TrOCR:** é mais pequena e mais rápida de construir, mas o `/transcricao/combinado` responde 503. Corre na raiz do repositório:

```bash
docker build -f api/Dockerfile --build-arg COM_PYLAIA=0 -t arquivoia-api .
docker run -p 5050:5000 -v "$(pwd)/api/modelos/arquivoia-modelos:/modelos:ro" arquivoia-api
# Windows (cmd): -v "%cd%\api\modelos\arquivoia-modelos:/modelos:ro"
```

## 3. Correr sem Docker (conda)

```bash
cd api
conda env create -f env.yaml
conda activate arquivoia-api
python run.py                    # http://127.0.0.1:5000
```

- O código da segmentação e da combinação vem do `research/`, que tem de estar ao lado de `api/`. Para outra pasta, define `ARQUIVOIA_RESEARCH`.
- O `/transcricao/combinado` precisa também do ambiente `pylaia` (ver [research/README.md](../research/README.md)). Indica o Python desse ambiente; o caminho vê-se com `conda env list`:

```bash
# macOS / Linux
export ARQUIVOIA_PYLAIA_PYTHON=~/anaconda3/envs/pylaia/bin/python
# Windows (Anaconda Prompt)
set ARQUIVOIA_PYLAIA_PYTHON=C:\Users\<utilizador>\anaconda3\envs\pylaia\python.exe
```

## 4. Endpoints

| Método | Caminho | O que faz |
|---|---|---|
| POST | `/transcricao/trocr` | página → linhas, só com o TrOCR (CER no teste: 13,5%) |
| POST | `/transcricao/combinado` | página → linhas, com o TrOCR e o PyLaia combinados (CER no teste: 12,2%; mais lento) |
| GET | `/transcricao/modelos` | origem dos modelos, pré-processamento, regras de combinação e métricas |
| GET/POST | `/registos/` | lista e cria registos paroquiais |
| GET | `/registos/<id>` | um registo |

O pedido de transcrição é `multipart/form-data`, com o campo `imagem` (jpg, png, tif ou bmp, até 50 MB).

```bash
curl -F "imagem=@pagina.jpg" http://localhost:5050/transcricao/combinado
```

Resposta (resumida):

```json
{"modo": "combinado", "n_linhas": 24, "n_rever": 5, "segundos": 61.3,
 "texto_corpo": "Aos dezaseis dias do mez...\n...",
 "linhas": [{"tipo": "corpo", "linha": 0, "texto": "Aos dezaseis dias do mez...",
             "confianca": 0.93, "rever": false, "caixa": [412, 230, 2210, 318],
             "origem": "trocr", "trocr": "...", "pylaia": "..."}]}
```

- `tipo`: `corpo`, `margem_esq` ou `margem_dir`.
- `linha`: a ordem de cima para baixo dentro do tipo.
- `caixa`: `[x0, y0, x1, y1]`, em píxeis da imagem original.
- `rever`: `true` quando a confiança é menor que 0,8, ou seja, a linha deve ser revista à mão.
- `origem`, `trocr` e `pylaia` só aparecem no modo combinado: o modelo escolhido e o que cada um leu.

## Desempenho

- Em CPU, uma página demora cerca de 1 minuto. O primeiro pedido demora mais, porque carrega o Kraken e o TrOCR.
- Em GPU é muito mais rápido.
- Os pedidos são atendidos um de cada vez.
- O TrOCR lê as linhas em lotes de 4. Para mudar o tamanho do lote, define `ARQUIVOIA_LOTE_TROCR`; com mais memória, um lote maior é mais rápido.

## Estrutura

```text
api/
├── app/
│   ├── __init__.py          create_app(): Swagger, blueprints, CORS (para o dashboard)
│   ├── config.py            caminhos e variáveis de ambiente
│   ├── routes/              transcricao.py, route.py (registos)
│   ├── schemas/             validação e documentação dos pedidos e respostas
│   └── services/            transcricao_service.py (segmentação + modelos), registo_service.py
├── Dockerfile               imagem da API e do PyLaia
├── docker-compose.yml       arranque local (lê o .env)
├── docker-compose.gpu.yml   extra para GPU NVIDIA
├── env.yaml                 ambiente conda (sem Docker)
├── requirements.txt         dependências pip (usadas no Docker)
└── run.py                   servidor de desenvolvimento
```
