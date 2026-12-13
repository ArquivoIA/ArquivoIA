## API

Flask + flask-smorest. Documentação interativa (Swagger) em http://127.0.0.1:5000/docs

### Instalar (Anaconda Prompt)

```
cd C:\Users\aulas.sj\Desktop\AndreM\DL\api
conda env create -f env.yaml
conda activate arquivoia-api
```

### Modelos

Gerados no research/ com `python exportar_modelos.py` (ver research/README.md).
Descomprimir o `arquivoia-modelos.zip` em `api\modelos\` (fica `api\modelos\arquivoia-modelos\manifest.json`).
A pasta `modelos/` não vai para o git. Outra pasta: `set ARQUIVOIA_MODELOS=D:\...\arquivoia-modelos`.

O código da segmentação e da combinação é o do `research/` (tem de estar ao lado de `api/`;
outra pasta: `set ARQUIVOIA_RESEARCH=...`).

### Correr

```
conda activate arquivoia-api
cd C:\Users\aulas.sj\Desktop\AndreM\DL\api
set ARQUIVOIA_PYLAIA_PYTHON=C:\Users\aulas.sj\anaconda3\envs\pylaia\python.exe
python run.py
```

(`ARQUIVOIA_PYLAIA_PYTHON` só é preciso para o `/transcricao/combinado`: o PyLaia corre no env
pylaia, num processo à parte. Ver o caminho com `conda env list`.)

### Endpoints de transcrição

| Método | Caminho | O que faz |
|---|---|---|
| POST | `/transcricao/trocr` | página -> linhas com o TrOCR (CER teste 13,5%) |
| POST | `/transcricao/combinado` | página -> linhas com TrOCR + PyLaia combinados (CER teste 12,2%; mais lento) |
| GET | `/transcricao/modelos` | origem dos modelos, pré-processamento, regras de combinação e métricas |

Pedido: `multipart/form-data` com o campo `imagem` (jpg, png, tif).

```
curl -F "imagem=@pagina.jpg" http://127.0.0.1:5000/transcricao/trocr
```

Resposta (resumida):

```json
{"modo": "trocr", "n_linhas": 24, "n_rever": 5, "segundos": 9.8,
 "texto_corpo": "Aos dezaseis dias do mez...\n...",
 "linhas": [{"tipo": "corpo", "linha": 0, "texto": "Aos dezaseis dias do mez...",
             "confianca": 0.93, "rever": false, "caixa": [412, 230, 2210, 318]}, ...]}
```

- `tipo`: `corpo`, `margem_esq` ou `margem_dir`; `linha`: ordem de cima para baixo dentro do tipo.
- `rever`: confiança < 0,8 -> a linha deve ser revista à mão.
- no modo combinado cada linha tem também `origem` (modelo escolhido), `trocr` e `pylaia`.

A primeira chamada demora mais (carrega o Kraken e o TrOCR). Os pedidos são atendidos um de cada vez.

### Docker

Configuração local em `api/.env` (porta e pasta dos modelos), lida automaticamente pelo
`docker compose`. Na primeira vez: copiar `api/.env.example` para `api/.env` e ajustar.

A imagem tem a API (Python 3.12, TrOCR + Kraken) e o PyLaia (Python 3.10, à parte), com as
versões de `research/env/`. Os modelos não vão na imagem: montam-se de `api\modelos\arquivoia-modelos`.

Na **raiz do repositório** (precisa de `api/` e de `research/`):

```
docker compose -f api/docker-compose.yml up --build
```

Com GPU NVIDIA (Docker Desktop com WSL2, ou Linux com nvidia-container-toolkit):

```
docker compose -f api/docker-compose.yml -f api/docker-compose.gpu.yml up --build
```

API em http://localhost:<API_PORTA do .env> (abre o Swagger). Parar: `Ctrl+C` ou `docker compose -f api/docker-compose.yml down`.

Imagem só com o TrOCR (mais pequena e rápida de construir; o `/transcricao/combinado` responde 503):

```
docker build -f api/Dockerfile --build-arg COM_PYLAIA=0 -t arquivoia-api .
docker run -p 5000:5000 -v "%cd%\api\modelos\arquivoia-modelos:/modelos:ro" arquivoia-api
```
