"""Assemble the static web demo into _site/ (what GitHub Pages serves).

    cd engine && cargo build --release --target wasm32-unknown-unknown --no-default-features
    python tools/build_site.py --serve      # then open http://localhost:8000

The page ships the same bot code as the repository: `python/nlhe_bot`, the dealer, the assets and
the Rust engine are copied as they are, so the demo cannot drift from the real bot.
"""
import argparse
import functools
import http.server
import os
import shutil
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "_site")
WASM = os.path.join(ROOT, "engine", "target", "wasm32-unknown-unknown", "release", "nlhe_core.wasm")
BOT_PARTS = ("python/nlhe_bot", "sim/local_sim.py", "assets", "web/py")


def bot_files():
    for part in BOT_PARTS:
        path = os.path.join(ROOT, part)
        if os.path.isfile(path):
            yield path
        for d, _, names in os.walk(path):
            if "__pycache__" not in d:
                yield from (os.path.join(d, n) for n in sorted(names))


def build():
    if not os.path.exists(WASM):
        raise SystemExit("engine not built for WebAssembly; run the cargo command in this file's docstring")
    shutil.rmtree(OUT, ignore_errors=True)
    shutil.copytree(os.path.join(ROOT, "web"), OUT, ignore=shutil.ignore_patterns("py"))
    shutil.copy(WASM, OUT)
    with zipfile.ZipFile(os.path.join(OUT, "bot.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for f in bot_files():
            z.write(f, os.path.relpath(f, ROOT).replace(os.sep, "/"))
    size = sum(os.path.getsize(os.path.join(d, n)) for d, _, ns in os.walk(OUT) for n in ns)
    print(f"built {OUT} ({size / 1024:.0f} KB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    build()
    if a.serve:
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=OUT)
        http.server.ThreadingHTTPServer(("127.0.0.1", a.port), handler).serve_forever()
