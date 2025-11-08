import json
import google.generativeai as genai

obj = getattr(genai, 'GenerativeModel', None)
out = {"exists": bool(obj)}
if obj is not None:
    try:
        out['dir'] = sorted([n for n in dir(obj) if not n.startswith('__')])
        out['callables'] = [n for n in dir(obj) if callable(getattr(obj, n))]
    except Exception as e:
        out['dir_error'] = str(e)
print(json.dumps(out, indent=2))
