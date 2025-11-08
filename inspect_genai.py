import json
import google.generativeai as genai


def safe_dir(obj):
    try:
        return sorted([n for n in dir(obj) if not n.startswith("__")])
    except Exception as e:
        return ["<dir-failed>:" + str(e)]

out = {
    "genai_file": getattr(genai, "__file__", None),
    "module_dir": safe_dir(genai),
    "has_types": hasattr(genai, "types"),
    "has_models": hasattr(genai, "models"),
    "has_responses": hasattr(genai, "responses"),
    "callables": [n for n in dir(genai) if callable(getattr(genai, n, None))],
}

if getattr(genai, "types", None) is not None:
    out["types_dir"] = safe_dir(genai.types)
if getattr(genai, "models", None) is not None:
    out["models_dir"] = safe_dir(genai.models)
if getattr(genai, "responses", None) is not None:
    out["responses_dir"] = safe_dir(genai.responses)

print(json.dumps(out, indent=2))
