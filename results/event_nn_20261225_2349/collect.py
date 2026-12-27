import os, sys, json, hashlib, subprocess, re, statistics, csv, time
from pathlib import Path
root=Path('/root/tiny-vllm-perf-lab'); p=Path(__file__).parent
os.chdir(root)
def run(name, cmd, env=None):
    r=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env)
    (p/name).write_bytes(('$ '+' '.join(map(str,cmd))+'\n').encode()+r.stdout+f'\nexit_code={r.returncode}\n'.encode())
    if r.returncode: raise RuntimeError(name)
    return r.stdout.decode(errors='replace')
def digest(x):
    h=hashlib.sha256()
    with x.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()
def hashes():
    paths=list(Path('src').glob('*'))+[Path('include/json.hpp'),Path('models/SmolLM2-1.7B-Instruct/prompts.json'),Path('models/SmolLM2-1.7B-Instruct/model.safetensors')]
    return {str(x):digest(x) for x in paths if x.is_file()}
before=hashes(); (p/'hashes_before.json').write_text(json.dumps(before,indent=2))
run('git_before.log',['git','status','--short']); run('source_before.diff',['git','diff','--','src'])
gpu=run('gpu_before.log',['mthreads-gmi'])
assert 'No running processes found' in gpu, 'GPU busy; stopping'
old=Path('results/mcu_nn_20261225_231200')
oldhash={line.split()[1]:line.split()[0] for line in (old/'sha256.log').read_text().splitlines()}
check={s:before.get(s)==h for s,h in oldhash.items() if s in before}
check['old_binary']=digest(old/'tiny-vllm')==oldhash[str(old/'tiny-vllm')]
(p/'existing_binary_check.json').write_text(json.dumps(check,indent=2))
assert all(check.values())
base=Path('docs/Baseline/baseline.md').read_text()
probe=base.split('```cpp\n',1)[1].split('```',1)[0]
(p/'probe.cpp').write_text(probe)
run('build_engine.log',['mcc','-O3','-std=c++17','--cuda-gpu-arch=mp_22','-Iinclude','-x','musa','src/main.cpp','src/kernels.mu','-L/usr/local/musa/lib','-lmublas','-lmusart','-o',str(p/'engine')])
run('build_probe.log',['g++','-O2','-shared','-fPIC','-I/usr/local/musa/include',str(p/'probe.cpp'),'-L/usr/local/musa/lib','-lmusart','-ldl','-o',str(p/'p.so')])
gpu=run('gpu_pre_run.log',['mthreads-gmi']); assert 'No running processes found' in gpu,'GPU busy; stopping'
env=os.environ.copy(); env['LD_PRELOAD']=str(p/'p.so'); env['LD_LIBRARY_PATH']='/usr/local/musa/lib:'+env.get('LD_LIBRARY_PATH','')
t=time.perf_counter()
with (p/'stdout.log').open('wb') as out, (p/'events.log').open('wb') as err:
    r=subprocess.run([str(p/'engine'),str(root/'models/SmolLM2-1.7B-Instruct')],env=env,stdout=out,stderr=err)
(p/'run_status.json').write_text(json.dumps({'exit_code':r.returncode,'instrumented_wall_seconds':time.perf_counter()-t},indent=2))
run('gpu_after.log',['mthreads-gmi'])
after=hashes(); (p/'hashes_after.json').write_text(json.dumps(after,indent=2)); assert before==after,'Source/input changed'
run('git_after.log',['git','status','--short']); run('source_after.diff',['git','diff','--','src'])
assert r.returncode==0,'Event run failed'
print('collection complete',p,flush=True)
