// Checks the WebAssembly build of the engine. Build it first, then run:
//   cd engine && cargo build --release --target wasm32-unknown-unknown --no-default-features
//   node --test tests/wasm_kernel.mjs
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";
import { loadKernel } from "../web/js/kernel.js";

const wasm = new URL("../engine/target/wasm32-unknown-unknown/release/nlhe_core.wasm", import.meta.url);
const kernel = await loadKernel(await readFile(wasm));

const ids = (s) => s.match(/../g).map((c) => "23456789TJQKA".indexOf(c[0]) * 4 + "cdhs".indexOf(c[1]));
const cards = (s) => [s.length / 2, ...ids(s)];
const range = (...hands) => [hands.length, ...hands.flatMap((h) => [...ids(h), 1])];

test("ranks hands in the right order", () => {
  const v = (s) => kernel.evaluate(cards(s));
  assert.ok(v("AhKhQhJhTh2c3d") > v("AsAdAcAh2c3d4s"));
  assert.equal(v("Ah2c3d4s5hKd9c") >> 20, 4); // the wheel is a straight
});

test("matches the exact equity of aces against kings", () => {
  const e = kernel.equity([200_000, 1, ...cards("AhAs"), 0, 1, ...range("KdKc")]);
  assert.ok(Math.abs(e - 0.81255) < 0.004, `equity ${e}`);
});

const river = (hand, iterations, limit) => [
  ...cards("Ks8d4c2h3s"), ...cards(hand), 1, 10, 50, 50, 0, 0, 1, 3, iterations, 4, 200, 1, limit,
  3, 0.33, 0.66, 1, 0, 0,
  ...range("Ac8c", "Ad8h", "9h8c", "Qs8s", "Jh8d", "Ah4s"),
  ...range("KhKd", "8h8s", "4h4d", "Jc9c", "Tc9d", "Jd7d", "Th6h"),
];
const checkShare = (out) => out[3];

test("solver bets the nuts and bluffs some of its air", () => {
  const nuts = checkShare(kernel.solve(river("KhKd", 200_000, 0)));
  const air = checkShare(kernel.solve(river("Jc9c", 200_000, 0)));
  assert.ok(nuts < 0.1, `nuts check ${nuts}`);
  assert.ok(air > 0.3 && air < 0.9, `air checks ${air}`);
});

test("solver stops at its deadline", () => {
  const t0 = performance.now();
  kernel.solve(river("KhKd", 2_000_000_000, 0.2));
  const ms = performance.now() - t0;
  assert.ok(ms > 150 && ms < 400, `took ${ms} ms`);
});

test("rejects duplicate cards", () => {
  assert.throws(() => kernel.evaluate(cards("AhAhQhJhTh")));
});
