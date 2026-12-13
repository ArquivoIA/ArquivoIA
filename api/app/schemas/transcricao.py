from marshmallow import Schema, fields
from flask_smorest.fields import Upload


class PaginaUploadSchema(Schema):
    imagem = Upload(required=True, metadata={"description": "imagem da página (jpg, png, tif)"})


class LinhaSchema(Schema):
    tipo = fields.Str(metadata={"description": "corpo, margem_esq ou margem_dir"})
    linha = fields.Int(metadata={"description": "nº da linha (de cima para baixo) dentro do tipo"})
    texto = fields.Str()
    confianca = fields.Float(metadata={"description": "0 a 1; perto de 1 = o modelo está seguro"})
    rever = fields.Bool(metadata={"description": "confiança abaixo do limiar: rever à mão"})
    caixa = fields.List(fields.Int(), metadata={"description": "[x0, y0, x1, y1] na imagem"})
    ## só no modo combinado
    origem = fields.Str(metadata={"description": "modelo escolhido para a linha (trocr ou pylaia)"})
    trocr = fields.Str(metadata={"description": "leitura do TrOCR"})
    pylaia = fields.Str(metadata={"description": "leitura do PyLaia"})


class TranscricaoSchema(Schema):
    modo = fields.Str()
    n_linhas = fields.Int()
    n_rever = fields.Int()
    texto_corpo = fields.Str(metadata={"description": "linhas do corpo, separadas por \\n"})
    linhas = fields.List(fields.Nested(LinhaSchema))
    segundos = fields.Float()
