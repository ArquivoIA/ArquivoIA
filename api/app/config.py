import os

## pastas do projeto: api/ e research/ estão lado a lado no repositório
API_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_DIR = os.path.dirname(API_DIR)


class Config:
    API_TITLE = "ArquivoIA API"
    API_VERSION = "v1"
    OPENAPI_VERSION = "3.0.3"
    OPENAPI_URL_PREFIX = "/"
    OPENAPI_SWAGGER_UI_PATH = "/docs"
    OPENAPI_SWAGGER_UI_URL = "https://cdn.jsdelivr.net/npm/swagger-ui-dist/"
    OPENAPI_REDOC_PATH = "/redoc"
    OPENAPI_REDOC_URL = "https://cdn.jsdelivr.net/npm/redoc/bundles/redoc.standalone.js"
    API_SPEC_OPTIONS = {
        "info": {
            "description": (
                "Transcrição automática (HTR) de registos paroquiais manuscritos.\n\n"
                "**Como experimentar:** abre `POST /transcricao/trocr`, carrega em *Try it out*, "
                "escolhe a imagem de uma página e carrega em *Execute*.\n\n"
                "- `/transcricao/trocr`: só o TrOCR (mais rápido)\n"
                "- `/transcricao/combinado`: TrOCR + PyLaia (mais exato, mais lento)\n"
                "- linhas com `rever: true` têm confiança < 0,8 e devem ser revistas à mão"
            ),
        },
    }

    MAX_CONTENT_LENGTH = 50 * 1024 * 1024  ## imagens até 50 MB

    ## ---- transcrição (HTR)
    ## o zip do research/exportar_modelos.py, descomprimido (tem manifest.json, trocr/, pylaia/, ...)
    MODELOS_DIR = os.environ.get("ARQUIVOIA_MODELOS", os.path.join(API_DIR, "modelos", "arquivoia-modelos"))
    ## código do pipeline (segmentação, máscara, combinação) é o mesmo do research/
    RESEARCH_DIR = os.environ.get("ARQUIVOIA_RESEARCH", os.path.join(REPO_DIR, "research"))
    ## só para /transcricao/combinado: o python do env pylaia, ex:
    ##   set ARQUIVOIA_PYLAIA_PYTHON=C:\Users\<user>\anaconda3\envs\pylaia\python.exe
    PYLAIA_PYTHON = os.environ.get("ARQUIVOIA_PYLAIA_PYTHON")
    LIMIAR_REVISAO = 0.8  ## abaixo desta confiança a linha fica com "rever": true
