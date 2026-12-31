"""Tiny job scheduler: runs shell commands from a job file (one per line, '#' = comment) with at most MAXJ experiment
processes alive at once (counting ones started elsewhere) and only when the GPU has >= MINFREE MiB free.
Every job gets thread limits and expandable CUDA segments. Finished/started lines are logged; re-running skips done jobs."""
import subprocess, time, sys, os
JOBS, MAXJ, MINFREE = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 12000
DONE = JOBS + '.done'; done = set(open(DONE).read().splitlines()) if os.path.exists(DONE) else set()
env = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
def alive():
    out = subprocess.run(['ps', '-eo', 'args'], capture_output=True, text=True).stdout.splitlines()
    return len({l for l in out if l.startswith('python3 scripts/') and not l.startswith('python3 scripts/scheduler')})
def free():
    try: return int(subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split()[0])
    except Exception: return 0
running = []
while True:
    jobs = [l.strip() for l in open(JOBS) if l.strip() and not l.startswith('#')]
    todo = [j for j in jobs if j not in done and j not in [r[0] for r in running]]
    for j, p in list(running):
        if p.poll() is not None:
            running.remove((j, p)); done.add(j); open(DONE, 'a').write(j + '\n'); print(time.strftime('%H:%M'), 'done', p.returncode, j[:120], flush=True)
    if not todo and not running: print('ALL DONE', flush=True); break
    if todo and alive() < MAXJ and free() >= MINFREE:
        j = todo[0]; running.append((j, subprocess.Popen(j, shell=True, env=env))); print(time.strftime('%H:%M'), 'start', j[:120], flush=True)
        time.sleep(40); continue
    time.sleep(20)
