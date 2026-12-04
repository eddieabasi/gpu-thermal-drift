#!/usr/bin/env python3
"""Manual cache-busted fetch of /results from a running pod. Usage: fetch_results.py POD_ID"""
import re, sys, time, pathlib, requests

pod = sys.argv[1]
base = f"https://{pod}-8000.proxy.runpod.net"
out = pathlib.Path(__file__).resolve().parent.parent / "results/pod"

def fetch_dir(sub=""):
    idx = requests.get(f"{base}/{sub}?t={time.time()}", timeout=15).text
    names = re.findall(r'href="([^"/?]+)"', idx)
    for name in names:
        if name in (".", ".."):
            continue
        target = out / sub / name
        # If the href looks like a directory, recurse.
        url = f"{base}/{sub}{name}?t={time.time()}"
        r = requests.get(url, timeout=60)
        ctype = r.headers.get("Content-Type", "")
        if "text/html" in ctype and "href=" in r.text and not name.endswith((".log", ".txt", ".csv", ".json", ".jsonl")):
            (out / sub / name).mkdir(parents=True, exist_ok=True)
            fetch_dir(f"{sub}{name}/")
        else:
            (out / sub).mkdir(parents=True, exist_ok=True)
            target.write_bytes(r.content)
            print("got", sub + name)

fetch_dir("")
fetch_dir("raw/")
fetch_dir("telemetry/")
fetch_dir("bench/")
