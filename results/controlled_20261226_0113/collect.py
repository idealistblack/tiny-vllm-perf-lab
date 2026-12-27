import subprocess, json, hashlib, os, csv, statistics, re, sys
from pathlib import Path
p=Path(__file__).resolve().parent
root=p.parent.parent
os.chdir(root)
def run(name,cmd,check=True):
 r=subprocess.run(list(map(str,cmd)),stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
 (p/name).write_bytes(('$ '+' '.join(map(str,cmd))+'\n').encode()+r.stdout+f'\nexit_code={r.returncode}\n'.encode())
 if check and r.returncode: raise RuntimeError(name)
 return r.stdout.decode(errors='replace')
def hashes():
 paths=list((root/'src').glob('*'))+[root/'models/SmolLM2-1.7B-Instruct/prompts.json',root/'models/SmolLM2-1.7B-Instruct/model.safetensors']
 result={}
 for x in paths:
  if x.is_file():
   h=hashlib.sha256()
   with x.open('rb') as f:
    for b in iter(lambda:f.read(8388608),b''):h.update(b)
   result[str(x.relative_to(root))]=h.hexdigest()
 return result
before=hashes();(p/'hashes_before.json').write_text(json.dumps(before,indent=2))
run('environment.log',['bash','-c','date -Is; uname -a; git rev-parse HEAD; git status --short; mcc --version; msys --version; mcu --version; mthreads-gmi; stat /dev/mtgpu*'])
run('source.diff',['git','diff','--','src'])
run('baseline_source.diff',['git','diff','4cd5735','--','src'],False)
s=(root/'src/main.cpp').read_text()
s='#include <chrono>\n#include <cassert>\n#include <musa_profiler_api.h>\n'+s
start=s.index('    for (const auto &entry : inputs.at("prompts"))')
end=s.index('    mublasHandle_t',start)
s=s[:start]+s[end:]
start=s.index('    for (int slot = 0; slot < is_slot_free.size()')
pre=s.index('        prefill(',start); preend=s.index('\n',pre)
call=s[pre:preend]
loop=s.index('    while (true)',start)
s=s[:start]+'''    const int groups[8][3]={{128,64,1},{32,64,1},{64,64,1},{256,64,1},{512,64,1},{128,32,1},{128,128,1},{128,64,2}};
    const int selected=argc>2?std::stoi(argv[2]):-1;
    const int warm=argc>3?std::stoi(argv[3]):1;
    const int measured=argc>4?std::stoi(argv[4]):3;
    const auto seed=inputs.at("prompts").at(0).get<std::vector<int>>();
    assert(seed.size()==37);
    using Clock=std::chrono::steady_clock;
    for(int gi=0;gi<8;++gi) {
      if(selected>=0 && selected!=gi)continue;
      int L=groups[gi][0], O=groups[gi][1], B=groups[gi][2];
      for(int rep=-warm;rep<measured;++rep) {
        queue={};
        std::iota(free_blocks.begin(),free_blocks.end(),0);
        assert(free_blocks.size()==NUM_BLOCKS);
        for(int slot=0;slot<BATCH_SIZE;++slot) {generated_tokens[slot].clear();current_prompt_len[slot]=0;last_generated_tokens[slot]=0;assert(is_slot_free[slot]);}
        std::vector<int> ids(L);for(int j=0;j<L;++j)ids[j]=seed[j%seed.size()];
        for(int slot=0;slot<B;++slot)queue.push(ids);
        assert(musaDeviceSynchronize()==musaSuccess);
        if(rep>=0)musaProfilerStart();
        auto t0=Clock::now(),tfirst=t0,tpre=t0,tend=t0;
        for(int slot=0;slot<B;++slot) {
'''+call+'''
          if(slot==0)tfirst=Clock::now();
        }
        tpre=Clock::now();
'''+s[loop:]
s=s.replace('if (std::find(eos_ids.begin(), eos_ids.end(), last_generated_tokens[slot]) != eos_ids.end())','if (generated_tokens[slot].size() >= static_cast<size_t>(O))')
a=s.index('            if (std::find(eos_ids.begin(), eos_ids.end(), max_token_idx)')
b=s.index('\n        }\n    }',a)
s=s[:a]+'''            last_generated_tokens[active_slot] = max_token_idx;
            generated_tokens[active_slot].push_back(max_token_idx);
            current_prompt_len[active_slot]++;
'''+s[b:]
s=s.replace('''        }
    }
    std::cout << "\\nOk bye!\\n";''','''        }
        bool done=true;
        for(int slot=0;slot<B;++slot)done=done && generated_tokens[slot].size()==static_cast<size_t>(O);
        if(done) {tend=Clock::now();break;}
    }
    if(rep>=0)musaProfilerStop();
    for(int slot=0;slot<B;++slot) {assert(generated_tokens[slot].size()==static_cast<size_t>(O));release_slot(slot);}
    int sync=musaDeviceSynchronize();assert(sync==musaSuccess);
    assert(free_blocks.size()==NUM_BLOCKS);
    auto blocks=free_blocks;std::sort(blocks.begin(),blocks.end());for(int i=0;i<NUM_BLOCKS;++i)assert(blocks[i]==i);
    assert(std::all_of(block_table.begin(),block_table.end(),[](int x){return x==-1;}));
    auto ms=[](auto a,auto b){return std::chrono::duration<double,std::milli>(b-a).count();};
    double total=ms(t0,tend),pf=ms(t0,tpre),dec=total-pf;
    std::cout << "BENCH,"<<gi<<","<<L<<","<<O<<","<<B<<","<<rep<<","<<ms(t0,tfirst)<<","<<pf<<","<<dec<<","<<dec/(O-1)<<","<<total<<","<<B*O*1000.0/total<<",CHECK_OK,"<<free_blocks.size()<<","<<sync<<std::endl;
      }
    }
    std::cout << "\\nOk bye!\\n";''')
assert 'BENCH,' in s
(p/'main.cpp').write_text(s)
for name in ['kernels.mu','kernels.muh','musa_compat.h']:(p/name).write_bytes((root/'src'/name).read_bytes())
run('build.log',['mcc','-O3','-std=c++17','--cuda-gpu-arch=mp_22','-Iinclude','-I'+str(p),'-x','musa',p/'main.cpp',p/'kernels.mu','-L/usr/local/musa/lib','-lmublas','-lmusart','-o',p/'engine'])
assert 'No running processes found' in run('gpu_prebench.log',['mthreads-gmi'])
out=run('benchmark_stdout.log',[p/'engine',root/'models/SmolLM2-1.7B-Instruct'])
rows=list(csv.reader(x for x in out.splitlines() if x.startswith('BENCH,')))
assert len(rows)==32 and out.count('Output token:')==2432
header=['group','L','O','B','rep','ttft_ms','prefill_ms','decode_ms','tpot_ms','total_ms','throughput','check','free_blocks','sync']
with (p/'benchmark_raw.csv').open('w') as f:
 w=csv.writer(f);w.writerow(header);w.writerows(r[1:] for r in rows)
with (p/'benchmark.csv').open('w') as f:
 w=csv.writer(f);w.writerow(header[:4]+header[5:11])
 for gi in range(8):
  rr=[r[1:] for r in rows if int(r[1])==gi and int(r[5])>=0]
  w.writerow(rr[0][:4]+[statistics.median(float(r[j]) for r in rr) for j in range(5,11)])
assert hashes()==before
run('gpu_after_bench.log',['mthreads-gmi'])
print('BENCH_COMPLETE',p,flush=True)
