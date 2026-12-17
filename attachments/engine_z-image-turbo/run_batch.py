# run_batch.py - draws a list of pictures with the engine, in groups: every part of the model is loaded once per group.
# Depends on: pipelines.py (Engine, Job). Used by: the start script next to this folder, which writes the job file.
# Usage: <Python of ComfyUI> run_batch.py <job file>   (environment variable COMFY_ROOT = the ComfyUI folder)
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

SETTINGS = ("prompt", "seed", "width", "height", "steps", "cfg")   # a setting that is not there keeps the value of the engine


def main():
    work = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    import pipelines
    started = time.perf_counter()
    engine = pipelines.Engine(stream_load=os.name == "nt")   # the fast reader of the model files is written for Windows
    ready = time.perf_counter() - started
    jobs, size, rows = work["jobs"], max(1, int(work["group"])), []
    for start in range(0, len(jobs), size):
        group, begun = jobs[start:start + size], time.perf_counter()
        made, _ = engine.generate_many(work["family"], [
            pipelines.Job(**{k: j[k] for k in SETTINGS if k in j}, loras=tuple((n, float(w)) for n, w in j.get("loras", [])))
            for j in group])
        seconds = (time.perf_counter() - begun) / len(group)
        for job, pictures in zip(group, made):
            Path(job["out"]).parent.mkdir(parents=True, exist_ok=True)
            pictures[0].save(job["out"])
            rows.append({"file": Path(job["out"]).name, "seconds": round(seconds, 1)})
            print(f"{len(rows)}/{len(jobs)}  {Path(job['out']).name}  {seconds:.1f} s", flush=True)
    total = time.perf_counter() - started
    print(f"{len(rows)} images in {total:.1f} s, {total / len(rows):.1f} s each, start included", flush=True)
    Path(work["report"]).write_text(json.dumps({"images": rows, "start_s": round(ready, 1), "total_s": round(total, 1),
                                                "each_s": round(total / len(rows), 1)}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
