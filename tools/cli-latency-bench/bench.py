#!/usr/bin/env python3
"""CLI and hook latency of two engramdb binaries on the same stores.

usage: bench.py <out dir> <name>=<binary> ... [--sizes 100,1000,5000] [--reps 30]

A store of N memories is written once with the first binary (`add`, no
embeddings), then copied per binary, and each binary builds its own index
from the files (`reindex`). Times are wall-clock p50 of `reps` runs, process
start-up included, models off (`[embeddings] provider = "none"`, no
reranker, NLI or T5 titles).
"""
import json, os, random, shutil, statistics, subprocess, sys, time

args = sys.argv[1:]
out = os.path.abspath(args.pop(0))
sizes = [100, 1000, 5000]
reps = 30
bins = []
while args:
    a = args.pop(0)
    if a == "--sizes":
        sizes = [int(x) for x in args.pop(0).split(",")]
    elif a == "--reps":
        reps = int(args.pop(0))
    else:
        n, b = a.split("=", 1)
        bins.append((n, os.path.abspath(b)))

if not bins:
    raise SystemExit(__doc__)

random.seed(7)
WORDS = ("async await buffer cache channel config daemon deadlock deploy docker "
         "embedding error file flaky handler hook index json lock logging memory "
         "migration model mutex network panic parser path pool query rank reindex "
         "retry runtime rust schema scope server session socket sqlite store stream "
         "sync task test thread timeout token tokio trait upgrade vector worker write "
         "backup restore cursor batch compaction fragment layout graph edge release "
         "review lint clippy format snapshot fixture registry project group global").split()
TYPES = ["decision", "convention", "hazard", "context", "debug"]

def env_for(root):
    e = {k: v for k, v in os.environ.items() if not k.startswith("ENGRAMDB_")}
    e.update({
        "ENGRAMDB_DATA_DIR": f"{root}/data", "ENGRAMDB_CONFIG_DIR": f"{root}/conf",
        "ENGRAMDB_REGISTRY_PATH": f"{root}/conf/registry.json",
        "ENGRAMDB_OFFLINE": "1", "ENGRAMDB_DAEMON_SOCKET": f"{root}/run/d.sock",
        "HOME": f"{root}/home", "XDG_RUNTIME_DIR": f"{root}/run",
        "ENGRAMDB_IN_PROCESS": "1", "RUST_LOG": "error",
        "ENGRAMDB_MODEL_CACHE_DIR": f"{root}/models",
    })
    for d in ("data", "conf", "home", "run"):
        os.makedirs(f"{root}/{d}", exist_ok=True)
    os.chmod(f"{root}/run", 0o700)
    return e

def run(b, env, cwd, argv, stdin=None, check=True):
    p = subprocess.run([b, *argv], env=env, cwd=cwd, input=stdin,
                       capture_output=True, text=True)
    if check and p.returncode != 0:
        raise SystemExit(f"{b} {argv} failed: {p.stdout}\n{p.stderr}")
    return p

def text(n):
    return " ".join(random.choice(WORDS) for _ in range(n))

def generate(n):
    src = f"{out}/gen/s{n}"
    if os.path.exists(f"{src}/.done"):
        return src
    shutil.rmtree(f"{out}/gen/s{n}", ignore_errors=True)
    os.makedirs(f"{src}/proj")
    name, b = bins[0]
    env = env_for(src)
    run(b, env, f"{src}/proj", ["init", "--no-embeddings"])
    with open(f"{src}/proj/.engramdb/config.toml", "a") as f:
        f.write('\n[embeddings]\nprovider = "none"\n\n[rerank]\nenabled = false\n\n'
                '[nli]\nenabled = false\n\n[title]\nstrategy = "keyword"\n')
    for i in range(n):
        m = i % 40
        run(b, env, f"{src}/proj", ["add", "-t", TYPES[i % 5], "-s", text(6), "-c", text(40),
            "-p", f"src/m{m}/f{i % 7}.rs", "-l", f"area{m % 8}.part{m % 3}",
            "--tags", f"{random.choice(WORDS)},{random.choice(WORDS)}",
            "--criticality", f"{0.3 + (i % 7) / 10:.1f}"])
    open(f"{src}/.done", "w").close()
    return src

def p50(b, env, cwd, argv, stdin=None):
    run(b, env, cwd, argv, stdin(10**6) if callable(stdin) else stdin)  # warm
    ts = []
    for i in range(reps):
        s = stdin(i) if callable(stdin) else stdin
        t = time.perf_counter()
        run(b, env, cwd, argv, s)
        ts.append((time.perf_counter() - t) * 1000)
    return statistics.median(ts)

results = {}
for n in sizes:
    src = generate(n)
    for name, b in bins:
        root = f"{out}/run/{name}/s{n}"
        shutil.rmtree(root, ignore_errors=True)
        os.makedirs(root)
        shutil.copytree(f"{src}/proj", f"{root}/proj")
        env = env_for(root)
        proj = f"{root}/proj"
        # Each binary indexes the same files itself.
        t = time.perf_counter()
        run(b, env, proj, ["reindex"])
        reindex_ms = (time.perf_counter() - t) * 1000
        run(b, env, proj, ["gc"], check=False)
        r = results.setdefault(f"s{n}", {}).setdefault(name, {})
        r["reindex (one run)"] = reindex_ms
        r["query filter text"] = p50(b, env, proj, ["--format", "json", "query", "--mode", "filter", "deadlock tokio mutex"])
        r["query rank path"] = p50(b, env, proj, ["--format", "json", "query", "--mode", "rank", "-p", "src/m3/f2.rs"])
        r["list"] = p50(b, env, proj, ["--format", "json", "list"])
        hooks = {
            "hook pre-tool-use": ("pre-tool-use", lambda i: json.dumps({"session_id": f"s{i}", "hook_event_name": "PreToolUse", "cwd": proj, "tool_name": "Read", "tool_input": {"file_path": f"{proj}/src/m3/f2.rs"}})),
            "hook post-tool-use": ("post-tool-use", lambda i: json.dumps({"session_id": f"s{i}", "hook_event_name": "PostToolUse", "cwd": proj, "tool_name": "Edit", "tool_input": {"file_path": f"{proj}/src/m3/f2.rs"}, "tool_response": {}})),
            "hook session-start": ("session-start", lambda i: json.dumps({"session_id": f"s{i}", "hook_event_name": "SessionStart", "cwd": proj, "source": "startup"})),
            "hook user-prompt-submit": ("user-prompt-submit", lambda i: json.dumps({"session_id": f"s{i}", "hook_event_name": "UserPromptSubmit", "cwd": proj, "prompt": "how do we avoid a deadlock with the tokio mutex"})),
        }
        for label, (ev, stdin) in hooks.items():
            r[label] = p50(b, env, proj, ["hook", ev], stdin)
        t = time.perf_counter()
        run(b, env, proj, ["add", "-t", "context", "-s", "one more", "-c", text(40)])
        r["add one (one run)"] = (time.perf_counter() - t) * 1000
        print(json.dumps({f"s{n}": {name: r}}), flush=True)

with open(f"{out}/results.json", "w") as f:
    json.dump(results, f, indent=1)
names = [n for n, _ in bins]
for size, by in results.items():
    print(f"\n{size}")
    rows = by[names[0]].keys()
    print("| measure | " + " | ".join(names) + " |")
    for row in rows:
        print(f"| {row} | " + " | ".join(f"{by[n][row]:.1f} ms" for n in names) + " |")
