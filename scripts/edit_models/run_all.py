"""Run several models over the same jobs on several GPUs, without exhausting the server's RAM.

    source scripts/edit_models/env.sh
    nohup setsid python scripts/edit_models/run_all.py --gpus 1 2 3 4 --max-parallel 3 --jobs jobs.jsonl \
        --image-root photos/ --out outputs/round1 > round1.log 2>&1 &

Starts run_edit.py once per task (MODEL or MODEL/N for N shards), in the given order, one per GPU.
- A task starts only on a GPU that has been idle for --idle seconds, with --start-ram GiB available, after the previous one has loaded.
- Available RAM is checked every 2 s. Below --stop-ram GiB the newest task is killed and queued again;
  nothing starts for the next 10 minutes.
- A running task keeps its GPU when someone else joins it. If it then fails, for example because the GPU
  memory is full, it is queued again for an idle GPU; that does not count as an attempt.
- Tasks mark themselves as the kernel's first choice if memory does run out, and die with this script.
To stop: touch <out>/STOP (or SIGTERM this script). To continue: run the same command again.
Logs: <out>/logs/<task>.log and <out>/logs/ram.csv.
"""

import argparse
import ctypes
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from run_edit import EXIT_GPU_FULL, available_ram_gib

TASKS = ["flux2-klein-9b", "qwen-image-2.1", "longcat-image-edit", "qwen-image-edit-2511/3", "firered-image-edit-1.1/3"]


def in_child():
    ctypes.CDLL("libc.so.6").prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG: never run without the monitor
    Path("/proc/self/oom_score_adj").write_text("1000")
    os.nice(10)


def rss_gib(pid):
    try:
        return int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
    except (OSError, IndexError):
        return 0.0


def gpu_pids():
    """{gpu index: set of pids computing on it}"""
    def query(q):
        out = subprocess.run(["nvidia-smi", q, "--format=csv,noheader"], capture_output=True, text=True, check=True)
        return [line.split(", ") for line in out.stdout.strip().splitlines()]
    index = {uuid: int(i) for i, uuid in query("--query-gpu=index,uuid")}
    pids = {i: set() for i in index.values()}
    for uuid, pid in query("--query-compute-apps=gpu_uuid,pid"):
        pids[index[uuid]].add(int(pid))
    return pids


def say(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpus", type=int, nargs="+", required=True)
    ap.add_argument("--tasks", nargs="+", default=TASKS, metavar="MODEL[/N]")
    ap.add_argument("--jobs", required=True, help="one or more files, separated by spaces")
    ap.add_argument("--image-root", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--start-ram", type=float, default=100)
    ap.add_argument("--stop-ram", type=float, default=50)
    ap.add_argument("--max-parallel", type=int, default=3)
    ap.add_argument("--idle", type=float, default=30)
    ap.add_argument("--attempts", type=int, default=3, help="per task, not counting stops for RAM or a shared GPU")
    ap.add_argument("--stagger", type=float, help="start the next task this many seconds after the last one instead of "
                    "after its first edit; only for models whose RAM use is known to be small")
    ap.add_argument("--later", nargs=2, action="append", default=[], metavar=("JOBS", "MODEL/N"),
                    help="another jobs file, queued as soon as it exists; give it its own N. Same --max-parallel for all")
    ap.add_argument("--edit-args", default="", help='passed on to every run_edit.py, e.g. --edit-args="--embeds DIR"')
    a = ap.parse_args()

    logs, stop = a.out / "logs", a.out / "STOP"
    logs.mkdir(parents=True, exist_ok=True)
    stop.unlink(missing_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: stop.touch())

    def shards(t):
        model, _, n = t.partition("/")
        return [(model, f"{i}/{n or 1}") for i in range(int(n or 1))]
    queue = [x for t in a.tasks for x in shards(t)]
    jobs_of, later, last_start = {}, list(a.later), 0  # jobs_of: task -> jobs file, when it is not --jobs
    running, tries, gave_up, quiet_until, next_log = {}, {}, [], 0, 0  # running: gpu -> dict
    last_busy = dict.fromkeys(a.gpus, 0)

    def kill(gpu):
        r = running.pop(gpu)
        r["p"].kill()
        r["p"].wait()
        queue.insert(0, r["task"])
        last_busy[gpu] = time.time()
        return r["task"]

    def start(gpu, task):
        nonlocal last_start
        last_start = time.time()
        path = logs / f"{task[0]}_{task[1].replace('/', 'of')}.log"
        f = open(path, "a")
        offset = f.seek(0, 2)
        p = subprocess.Popen([sys.executable, "-u", str(Path(__file__).with_name("run_edit.py")), "--model", task[0],
                              "--shard", task[1], "--gpu", str(gpu), "--jobs", *jobs_of.get(task, a.jobs).split(), "--image-root", a.image_root,
                              "--out", str(a.out), *a.edit_args.split()], stdout=f, stderr=subprocess.STDOUT, preexec_fn=in_child)
        f.close()
        running[gpu] = dict(p=p, task=task, log=path, offset=offset, t=time.time(), loaded=False, shared=False)
        say("start", *task, "on GPU", gpu, "pid", p.pid, f"available RAM {available_ram_gib():.0f} GiB")

    while queue or running or later:
        ram, now = available_ram_gib(), time.time()
        for jobs, t in [x for x in later if Path(x[0]).exists()]:
            later.remove([jobs, t])
            jobs_of.update(dict.fromkeys(shards(t), jobs))
            queue += shards(t)
            say("queued", t, "for", jobs)
        if now >= next_log:
            with open(logs / "ram.csv", "a") as f:
                f.write(f"{time.strftime('%F %T')},{ram:.1f}," + ";".join(
                    f"{r['task'][0]}:{rss_gib(r['p'].pid):.1f}" for r in running.values()) + "\n")
            next_log = now + 30
        if stop.exists():
            for r in running.values():
                r["p"].kill()
                r["p"].wait()
            sys.exit("stopped on request")
        if ram < a.stop_ram and running:
            gpu = max(running, key=lambda g: running[g]["t"])
            quiet_until = now + 600
            say(f"RAM LOW ({ram:.0f} GiB): killed", *kill(gpu))
            continue  # check again at once: more may have to go
        try:
            pids = gpu_pids()
        except (subprocess.CalledProcessError, ValueError, KeyError) as e:
            say("nvidia-smi:", repr(e))
            time.sleep(2)
            continue
        for gpu in a.gpus:
            others = pids[gpu] - ({running[gpu]["p"].pid} if gpu in running else set())
            if others:
                last_busy[gpu] = now
                if gpu in running and not running[gpu]["shared"]:
                    running[gpu]["shared"] = True
                    say(f"GPU {gpu} is now shared with pid {others}; keeping", *running[gpu]["task"])
        for gpu, r in list(running.items()):
            if not r["loaded"]:
                with open(r["log"]) as f:
                    f.seek(r["offset"])
                    r["loaded"] = "\n1/" in f.read()  # first edit done: every component has been used
            code = r["p"].poll()
            if code is None:
                continue
            del running[gpu]
            say("done" if code == 0 else f"exit {code}", *r["task"], f"after {(now - r['t']) / 60:.0f} min")
            if code == EXIT_GPU_FULL:
                last_busy[gpu] = now
            if code and r["shared"]:
                queue.insert(0, r["task"])
            elif code:
                tries[r["task"]] = tries.get(r["task"], 0) + 1
                (queue if tries[r["task"]] < a.attempts else gave_up).append(r["task"])
                quiet_until = max(quiet_until, now + 60)
        if (queue and len(running) < a.max_parallel and now >= quiet_until and ram >= a.start_ram
                and (all(r["loaded"] for r in running.values()) if a.stagger is None else now - last_start >= a.stagger)):
            for gpu in a.gpus:
                if gpu not in running and now - last_busy[gpu] >= a.idle:
                    start(gpu, queue.pop(0))
                    break
        time.sleep(2)
    say("all done" if not gave_up else f"gave up on {gave_up}")
    sys.exit(bool(gave_up))


if __name__ == "__main__":
    main()
