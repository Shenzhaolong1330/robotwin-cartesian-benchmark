"""Stable executable-AST digest across Python 3.10–3.13 (empty optional fields vary)."""
import ast
import hashlib
import json


def _structure(value):
    if isinstance(value, ast.AST):
        fields = {k: _structure(v) for k, v in ast.iter_fields(value) if v is not None and v != []}
        return [type(value).__name__, fields]
    if isinstance(value, list):
        return [_structure(v) for v in value]
    return value


def method_digest(method, include_signature):
    body = list(method.body)
    if ast.get_docstring(method, clean=False) is not None:
        body = body[1:]
    arguments = method.args if include_signature else method.args.defaults
    encoded = json.dumps(_structure([arguments, body]), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()
