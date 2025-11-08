import inspect
import json
import google.generativeai as genai

items = ['get_model', 'get_base_model', 'list_models', 'GenerativeModel']

out = {}
for name in items:
    obj = getattr(genai, name, None)
    if obj is None:
        out[name] = None
        continue
    try:
        out[name] = {
            'type': type(obj).__name__,
            'repr': repr(obj)[:200]
        }
        try:
            out[name]['signature'] = str(inspect.signature(obj))
        except Exception as e:
            out[name]['signature_error'] = str(e)
        try:
            out[name]['doc'] = (inspect.getdoc(obj) or '')[:1000]
        except Exception as e:
            out[name]['doc_error'] = str(e)
    except Exception as e:
        out[name] = {'error': str(e)}

# Also inspect GenerativeModel.generate_content
GM = getattr(genai, 'GenerativeModel', None)
if GM is not None:
    try:
        fn = getattr(GM, 'generate_content', None)
        out['GenerativeModel.generate_content'] = {
            'callable': bool(callable(fn)),
        }
        try:
            out['GenerativeModel.generate_content']['signature'] = str(inspect.signature(fn))
        except Exception as e:
            out['GenerativeModel.generate_content']['signature_error'] = str(e)
    except Exception as e:
        out['GenerativeModel.generate_content'] = {'error': str(e)}

print(json.dumps(out, indent=2))
