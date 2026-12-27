import json
from collections import Counter
from pathlib import Path
p=Path(__file__).parent
j=json.loads((p/'runtime_alias.json').read_text())
print(type(j), list(j)[:10] if isinstance(j,dict) else len(j))
e=j.get('traceEvents',[]) if isinstance(j,dict) else j
print('events',len(e))
for x in e:
    if 'gemm_small_kernel' in str(x.get('name','')):
        print('first_target',x)
        break
print('cats',Counter(x.get('cat','') for x in e))
print('prompt_lengths',[len(x) for x in json.loads(Path('models/SmolLM2-1.7B-Instruct/prompts.json').read_text())['prompts']])
