import subprocess, json, hashlib, csv, re
from pathlib import Path
p=Path(__file__).resolve().parent
root=p.parent.parent
model=root/'models/SmolLM2-1.7B-Instruct'
def run(name,args):
    r=subprocess.run(args,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    (p/name).write_text('$ '+' '.join(map(str,args))+'\n'+r.stdout+'\nexit_code='+str(r.returncode)+'\n')
    return r
run('git_status.log',['git','status','--short'])
run('source.diff',['git','diff','--','src/main.cpp','src/kernels.mu','src/kernels.muh'])
run('mcu_help.log',['mcu','--help'])
run('gpu_before.log',['mthreads-gmi'])
run('runtime.log',[str(p/'tiny-vllm'),str(model)])
for skip,n in [(0,37),(24,34),(48,33)]:
    r=run('nn_p%d.log'%n,['mcu','--kernel-name-base','function','-k','gemm_small_kernel','-s',str(skip),'-c','1','-o',str(p/('nn_p%d_verified.mcu-rep'%n)),str(p/'tiny-vllm'),str(model)])
    print(n,r.returncode,r.stdout[-10000:])
files=['src/main.cpp','src/kernels.mu','src/kernels.muh','src/musa_compat.h','include/json.hpp','models/SmolLM2-1.7B-Instruct/prompts.json','models/SmolLM2-1.7B-Instruct/model.safetensors',str((p/'tiny-vllm').relative_to(root))]
with (p/'sha256.log').open('w') as f:
    for name in files:
        h=hashlib.sha256()
        with (root/name).open('rb') as src:
            for b in iter(lambda:src.read(1048576),b''):h.update(b)
        f.write(h.hexdigest()+'  '+name+'\n')
e=json.loads((p/'runtime_alias.json').read_text())['traceEvents']
t=[x for x in e if 'gemm_small_kernel' in x.get('name','')]
with (p/'call_evidence.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['matched_launch_index','prompt_index','layer','M','N','K','batch','grid','block','correlation_id','trace_ts_us'])
    lens=[37,34,33,34]
    for i,x in enumerate(t):w.writerow([i,i//24,i%24,64,lens[i//24],lens[i//24],32,x['args']['Grid'],x['args']['Block'],x['args']['Correlation ID'],x['ts']])
old=(root/'results/mcu_all_20261223_1827/runtime_alias.log').read_text()
new=(p/'runtime.log').read_text()
a=re.findall(r'token index: (\d+)',old);b=re.findall(r'token index: (\d+)',new)
(p/'token_comparison.log').write_text(f'reference_tokens={len(a)} current_tokens={len(b)} indices_equal={a==b}\nThis checks repetition only, not reference accuracy. Logit values differ.\n')
print('tokens',len(a),len(b),a==b,'target_launches',len(t))
