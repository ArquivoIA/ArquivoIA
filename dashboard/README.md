## DASHBOARD

Interface web (HTML + JS, sem dependências) para testar os modelos através da API.

### Como usar

1. Arrancar a API (pasta `api/`):
   ```bash
   cd api
   docker compose up -d
   ```
2. Abrir `dashboard/index.html` no browser (duplo clique), ou servir a pasta:
   ```bash
   cd dashboard
   python -m http.server 8080
   # abrir http://localhost:8080
   ```
3. Confirmar o endereço da API no canto superior direito (por omissão `http://localhost:5050`;
   também se pode passar `?api=http://outro-servidor:5000` no URL).
4. Arrastar a imagem da página, escolher o modo (TrOCR ou TrOCR + PyLaia) e carregar em **Transcrever**.

### O que mostra

- a página com as caixas de cada linha (verde = confiança alta, âmbar = a rever, tracejado = margem);
- a transcrição linha a linha, com a confiança e, no modo combinado, a leitura de cada modelo;
- o texto corrido e o JSON devolvido pela API;
- as métricas dos modelos no conjunto de teste (lidas de `GET /transcricao/modelos`).

As linhas podem ser corrigidas à mão. As correções entram no `.txt` e no `.json` guardados.
