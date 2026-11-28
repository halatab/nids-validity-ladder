"""Reliable Python orchestrator for N5b (Git Bash job control is unreliable on Windows).
Per dataset: harvest 5 design seeds (pool<=3) -> retrain -> eval 5 seeds (pool<=3) -> report."""
import subprocess, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); PY = os.path.join(HERE, "stageN5b.py")
CWD = "<REPO_ROOT>"
env = dict(os.environ, PYTHONPATH=CWD, PYTHONWARNINGS="ignore", N5_SKIP_TOP5="1",
           OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def run_pool(cmds, maxj):
    pending = list(cmds); running = []
    while pending or running:
        while pending and len(running) < maxj:
            args, lf = pending.pop(0); f = open(lf, "w")
            p = subprocess.Popen([sys.executable] + args, env=env, cwd=CWD, stdout=f, stderr=subprocess.STDOUT)
            running.append((p, f, args)); log("launched " + " ".join(args[1:]))
        time.sleep(3); still = []
        for p, f, args in running:
            if p.poll() is None: still.append((p, f, args))
            else: f.close(); log("done " + " ".join(args[1:]) + " exit " + str(p.returncode))
        running = still

def run1(args, lf):
    f = open(lf, "w"); p = subprocess.Popen([sys.executable] + args, env=env, cwd=CWD, stdout=f, stderr=subprocess.STDOUT)
    p.wait(); f.close(); log("done " + " ".join(args[1:]) + " exit " + str(p.returncode)); return p.returncode

for DS in ("2017", "2018"):
    log(f"===== {DS} HARVEST =====")
    run_pool([([PY, DS, "harvest", str(d)], f"{HERE}/n5b_{DS}_harv_{d}.log") for d in (42, 1, 2, 3, 4)], 3)
    log(f"===== {DS} RETRAIN =====")
    run1([PY, DS, "retrain"], f"{HERE}/n5b_{DS}_retrain.log")
    log(f"===== {DS} EVAL =====")
    run_pool([([PY, DS, "eval", str(s)], f"{HERE}/n5b_{DS}_eval_{s}.log") for s in (10, 11, 12, 13, 14)], 3)
    log(f"===== {DS} REPORT =====")
    run1([PY, DS, "report"], f"{HERE}/n5b_{DS}_report.log")
    log(f"===== {DS} DONE =====")
log("N5B_ALL_DONE")
