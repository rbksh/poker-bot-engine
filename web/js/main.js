import { startBot } from "./bot.js";
import { numberLines } from "./lines.js";
import { setupLive } from "./live.js";
import { setupPlay } from "./play.js";
import { setupTheme } from "./theme.js";

const $ = (id) => document.getElementById(id);

setupTheme($("theme"));
numberLines(document);

const started = performance.now();
const call = startBot({
  onProgress: (part, state) => { $(`st-${part}`).textContent = state; },
  onReady: async () => {
    const seconds = ((performance.now() - started) / 1000).toFixed(1);
    $("st-note").textContent = `Ready in ${seconds} seconds. The bot now runs on your device.`;
    await startPlay();
    await startLive();
  },
  onFailed: (error) => {
    console.error(error);
    $("st-note").textContent = "The bot could not start. Check your connection, then reload the page.";
    $("play-status").textContent = $("live-event").textContent = "THE BOT COULD NOT START";
  },
});
const startPlay = setupPlay(call);
const startLive = setupLive(call);
