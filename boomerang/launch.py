"""Run with colab exec -s SESSION -f launch.py after uploading the job archive."""
import os,subprocess,pathlib
root=pathlib.Path('/content/jd')
root.mkdir(exist_ok=True)
subprocess.run(['tar','-xzf','/content/jdpass1.tar.gz','-C',str(root)],check=True)
nt=min(os.cpu_count(),12)
if pathlib.Path('/sys/fs/cgroup/cpu.max').exists():
    cp,period=pathlib.Path('/sys/fs/cgroup/cpu.max').read_text().split()
    if cp!='max': nt=min(nt,max(1,int(cp)//int(period)))
job=f'''set -ex
g++ -std=c++17 -O3 -march=native -fPIC -fopenmp -Ikit -shared env.cpp -o env.so
OMP_WAIT_POLICY=ACTIVE python -u train.py --threads {nt} --games 1024 --save 100 --log 10 --iters 12000 --hours 2.0
'''
p=subprocess.Popen(['bash','-c',job],cwd=root,stdout=open(root/'train.log','w'),stderr=subprocess.STDOUT,start_new_session=True,stdin=subprocess.DEVNULL)
print('Training started',p.pid,nt,flush=True)
