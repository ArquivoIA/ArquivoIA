from marshmallow import Schema, fields, validate


class RegistoSchema(Schema):
    id = fields.Int(dump_only=True)
    tipo = fields.Str(required=True, validate=validate.OneOf(["batismo", "casamento", "obito"]))
    local = fields.Str(required=True)
    ano = fields.Int(required=True)


class RegistoQuerySchema(Schema):
    tipo = fields.Str()