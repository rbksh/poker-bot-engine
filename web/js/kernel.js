// Loads the Rust engine (compiled to WebAssembly) and exposes its three calls on flat
// Float64Arrays. Used by the browser worker and by tests/wasm_kernel.mjs under Node.
const MAX_ACTIONS = 8;

export async function loadKernel(bytes) {
  const { instance } = await WebAssembly.instantiate(bytes, {
    env: { now_ms: () => performance.now() },
  });
  const x = instance.exports;

  // Copy the input in, run, and always release it. Memory can grow during a call, so views
  // onto it are created fresh each time and never kept.
  function withInput(values, fn) {
    const n = values.length;
    const ptr = x.alloc_f64(n);
    new Float64Array(x.memory.buffer, ptr, n).set(values);
    try {
      return fn(ptr, n);
    } finally {
      x.free_f64(ptr, n);
    }
  }

  return {
    evaluate: (v) => withInput(v, (p, n) => x.evaluate(p, n) >>> 0),
    equity: (v) => withInput(v, (p, n) => x.equity_vs_ranges(p, n)),
    solve: (v) => withInput(v, (p, n) => {
      const size = 1 + 3 * MAX_ACTIONS;
      const out = x.alloc_f64(size);
      try {
        const k = x.mccfr_solve(p, n, out);
        return new Float64Array(x.memory.buffer, out, 1 + 3 * k).slice();
      } finally {
        x.free_f64(out, size);
      }
    }),
  };
}
