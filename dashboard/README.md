# Dashboard — ArquivoIA

Interface web para testar os modelos: carregas a imagem de uma página e vês a transcrição linha a linha, com as linhas assinaladas na imagem.

É um único ficheiro, `index.html` (HTML, CSS e JavaScript), sem instalação nem dependências. Fala com a [API](../api/README.md).

## Como abrir

1. **Arranca a API** (ver [api/README.md](../api/README.md)):
   ```bash
   cd api
   docker compose up -d
   ```
2. **Abre o dashboard** de uma destas formas:
   - duplo clique em `dashboard/index.html`;
   - ou serve a pasta e abre http://localhost:8080:
     ```bash
     cd dashboard
     python -m http.server 8080
     ```
3. **Arrasta a imagem da página** (jpg, png, tif ou bmp) para a zona "Arraste o que deseja transcrever", ou clica nela para escolher o ficheiro.
4. **Escolhe o modo:**
   - *TrOCR + PyLaia combinados*: mais exato;
   - *Só TrOCR*: mais rápido.
5. **Carrega em Transcrever.** Em CPU demora cerca de 1 minuto; o primeiro pedido demora mais.

### Endereço da API

Por omissão, o dashboard usa `http://localhost:5050`, a porta do `api/.env`. Se a API estiver noutro endereço, passa-o no URL:

```text
index.html?api=http://192.168.1.20:5000
```

## O que mostra

- **A página** com uma caixa à volta de cada linha:
  - verde: confiança alta;
  - âmbar: a rever;
  - tracejado: notas de margem.

  Passar o rato por uma caixa realça a linha correspondente na transcrição, e ao contrário também.
- **Linha a linha:** o texto lido, separado em margem esquerda, corpo e margem direita, com a confiança e o carimbo *rever* nas linhas abaixo de 0,8. No modo combinado aparece também o que cada modelo leu e qual foi escolhido.
- **Texto corrido** e **JSON:** a resposta completa da API.
- **Correções:** clica no texto de uma linha para a corrigir. As correções entram em *Copiar texto*, *Guardar .txt* e *Guardar .json*.

## Problemas comuns

| Sintoma | Causa |
|---|---|
| "a API não respondeu" | a API não está ligada, ou está noutra porta (ver `api/.env` e `?api=`) |
| erro 503 | faltam os modelos em `api/modelos/arquivoia-modelos`, ou o PyLaia não está configurado (só no modo combinado) |
| a imagem não aparece | o browser não mostra TIFF; a transcrição funciona na mesma |
