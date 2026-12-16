// Runs the real Python bot off the main thread: Pyodide for Python, WebAssembly for Rust.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";
import { loadKernel } from "./kernel.js";

const progress = (part, state) => postMessage({ type: "progress", part, state });

async function bytes(url) {
  const r = await fetch(new URL(url, import.meta.url));
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.arrayBuffer();
}

async function boot() {
  progress("engine", "LOADING");
  const kernel = await loadKernel(await bytes("../nlhe_core.wasm"));
  progress("engine", "READY");

  progress("python", "LOADING");
  const py = await loadPyodide();
  await py.loadPackage("numpy");
  progress("python", "READY");

  progress("bot", "LOADING");
  py.registerJsModule("_nlhe_wasm", kernel);
  py.unpackArchive(await bytes("../bot.zip"), "zip", { extractDir: "/bot" });
  py.runPython(`
import sys
sys.path[:0] = ["/bot/python", "/bot/sim", "/bot/web/py", "/bot/web/py/browser"]
import session
from nlhe_bot import engine, preflop, pushfold
assert engine.BACKEND == "rust"
preflop.load(); pushfold.compat_matrix()  # build the lookup tables now, not mid-hand
`);
  progress("bot", "READY");
  return py.globals.get("session").call;
}

const ready = boot();
ready.then(() => postMessage({ type: "ready" }),
  (e) => postMessage({ type: "failed", error: String(e.message || e) }));

// Calls are synchronous inside Python, so they run one at a time in arrival order.
onmessage = async ({ data: { id, name, method, args } }) => {
  try {
    const call = await ready;
    postMessage({ type: "reply", id, value: JSON.parse(call(name, method, JSON.stringify(args))) });
  } catch (e) {
    postMessage({ type: "reply", id, error: String(e.message || e) });
  }
};
