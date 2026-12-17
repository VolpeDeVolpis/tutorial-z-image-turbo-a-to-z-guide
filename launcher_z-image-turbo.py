#!/usr/bin/env python3
"""Launcher of our optimized engine for z-image-turbo: one line of a text file = one picture.

Double click on it (or run it without anything) and it guides you: it finds your ComfyUI, checks the model files, asks what
to draw, opens the folder of the pictures at the end. Or use it from the terminal:

  python launcher_z-image-turbo.py                          draws every line of prompts_z-image-turbo.txt into the folder «images»
  python launcher_z-image-turbo.py --prompts mine.txt       your own file, one prompt per line
  python launcher_z-image-turbo.py --prompt "a red fox"     only this one
  python launcher_z-image-turbo.py --dry-run                shows the work, starts nothing

It uses the ComfyUI you already have: it looks for it around this folder, or you say where it is with --comfyui. It downloads
nothing and sends nothing on the internet.
The folder «engine_z-image-turbo» must stay next to this file. Settings: the ones of our best measured run.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE = HERE / "engine_z-image-turbo"
CONFIG = {'width': 1024, 'height': 1024, 'seed': 1234}
MODELS = {'z_image_turbo_bf16.safetensors': 'models/diffusion_models', 'qwen_3_4b.safetensors': 'models/text_encoders', 'ae.safetensors': 'models/vae'}   # file -> its folder inside ComfyUI
MEMORY = HERE / "launcher_settings.json"   # only the folder of ComfyUI you typed
FAMILY, GROUP = 'zimage', 6
# the options you can change without opening this file -> the name in the job
OPTIONS = {"seed": ["seed"], "width": ["width"], "height": ["height"], "steps": ["steps"], "cfg": ["cfg"]}
PYTHONS = ("python_env/python.exe", "../python_embeded/python.exe", "venv/Scripts/python.exe", ".venv/Scripts/python.exe",
           "venv/bin/python", ".venv/bin/python")


def ask(text):
    """An answer from the keyboard; nothing when nobody can answer."""
    try:
        return input(text)
    except EOFError:
        return ""


def is_comfyui(folder):
    return all((folder / name).exists() for name in ("main.py", "nodes.py", "folder_paths.py", "comfy"))


def find_comfyui(given):
    """The folder of ComfyUI: the one given, the variable COMFYUI_PATH, or one found near this script. None = not found."""
    if given or os.environ.get("COMFYUI_PATH"):
        folder = Path(given or os.environ["COMFYUI_PATH"]).expanduser().resolve()
        return next((f for f in (folder, folder / "ComfyUI") if is_comfyui(f)), None)
    for base in (Path.cwd(), HERE, *HERE.parents):
        try:
            for folder in (base, *sorted(p for p in base.iterdir() if p.is_dir() and "comfy" in p.name.lower())):
                for candidate in (folder, folder / "ComfyUI"):
                    if is_comfyui(candidate):
                        return candidate
        except OSError:
            continue
    return None


def remembered():
    try:
        return json.loads(MEMORY.read_text(encoding="utf-8")).get("comfyui")
    except (OSError, ValueError):
        return None


def ask_comfyui():
    """Asks until the folder is the right one; an empty answer stops."""
    while True:
        answer = ask("ComfyUI not found. Paste here its folder (the one with main.py), or press Enter to stop: ").strip().strip('"')
        if not answer:
            return None
        found = find_comfyui(answer)
        if found:
            MEMORY.write_text(json.dumps({"comfyui": str(found)}), encoding="utf-8")
            return found
        print("There is no ComfyUI in that folder.")


def missing_models(comfyui):
    """Model files not in the usual folders (ComfyUI may also read others: then it is only a warning)."""
    return [f"{name}  ->  ComfyUI/{folder}" for name, folder in MODELS.items() if not any((comfyui / folder).rglob(name))]


def ask_prompts():
    print("What do you want to draw?  Press Enter to use the list in prompts_z-image-turbo.txt, or write one prompt here:")
    answer = ask("> ").strip()
    return [answer] if answer else None


def find_python(given, comfyui):
    """The Python ComfyUI runs with (it has the right libraries), or this one."""
    if given:
        return given
    return next((str((comfyui / p).resolve()) for p in PYTHONS if (comfyui / p).exists()), sys.executable)


def main():
    parser = argparse.ArgumentParser(description="Draw many pictures with z-image-turbo and our engine")
    parser.add_argument("--prompts", default=None, help="text file, one prompt per line")
    parser.add_argument("--prompt", action="append", help="one prompt; it can be repeated")
    parser.add_argument("--output", default="images", help="folder of the pictures")
    parser.add_argument("--lora", action="append", default=[], metavar="FILE=WEIGHT", help="a LoRA of ComfyUI; it can be repeated")
    parser.add_argument("--comfyui", help="folder of ComfyUI")
    parser.add_argument("--python", help="the Python of ComfyUI")
    parser.add_argument("--dry-run", action="store_true", help="show the work and start nothing")
    for name in OPTIONS:
        parser.add_argument("--" + name, type=float if name == "cfg" else int, default=None)
    args = parser.parse_args()
    guided = len(sys.argv) == 1 and sys.stdin is not None and sys.stdin.isatty()
    if guided:
        args.prompt = ask_prompts()
    if args.prompt:
        prompts = args.prompt
    else:
        lines = Path(args.prompts or HERE / "prompts_z-image-turbo.txt").read_text(encoding="utf-8-sig").splitlines()
        prompts = [line.strip() for line in lines if line.strip() and not line.startswith("#")]
    if not prompts:
        parser.error("no prompt: write one per line in the text file")
    settings = {**CONFIG, **{name: getattr(args, name) for name in OPTIONS if getattr(args, name) is not None}}
    if args.lora:
        settings["loras"] = [item.rsplit("=", 1) if "=" in item else [item, 1.0] for item in args.lora]
    output = Path(args.output).resolve()
    jobs = [{**settings, "prompt": text, "out": str(output / f"{number:03d}.png")} for number, text in enumerate(prompts, 1)]
    work = {"family": FAMILY, "group": GROUP, "jobs": jobs, "report": str(output / "report.json")}
    comfyui = find_comfyui(args.comfyui) or (None if args.comfyui else find_comfyui(remembered() or "") if remembered() else None)
    if comfyui is None and guided:
        comfyui = ask_comfyui()
    if args.dry_run:
        print(json.dumps({"dry_run": True, "comfyui": str(comfyui or "not found: use --comfyui"), "work": work}, ensure_ascii=False))
        return 0
    if comfyui is None:
        print("ComfyUI not found. Say where it is:  --comfyui <folder with main.py>")
        return 2
    for line in missing_models(comfyui):
        print("Model file not found in its usual folder:", line)
    print(f"ComfyUI found. {len(jobs)} pictures to draw, one model loading for every {GROUP}.", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        job_file = Path(folder) / "work.json"
        job_file.write_text(json.dumps(work, ensure_ascii=False), encoding="utf-8")
        done = subprocess.run([find_python(args.python, comfyui), str(ENGINE / "run_batch.py"), str(job_file)],
                              env={**os.environ, "COMFY_ROOT": str(comfyui)})
    if done.returncode == 0:
        print("Your pictures are in the folder:", output.name)
    if guided:
        if done.returncode == 0 and hasattr(os, "startfile"):
            os.startfile(output)
        ask("Press Enter to close.")
    return done.returncode


if __name__ == "__main__":
    raise SystemExit(main())
