// Exhibit B: the bot plays sit-and-gos by itself while the exhibit is on screen.
import { chips, createTable, describe } from "./table.js";
import { showLive } from "./why.js";

const $ = (id) => document.getElementById(id);
const ORDINAL = ["", "1ST", "2ND", "3RD", "4TH", "5TH", "6TH", "7TH", "8TH"];

export function setupLive(call) {
  const draw = createTable($("live-table"), 8);
  let playing = false;
  let visible = false;
  let speed = 4;
  let busy = false;
  let timer = 0;

  function headline(f) {
    if (f.place) return `NLHE-BOT FINISHED ${ORDINAL[f.place]}`;
    if (!f.net) return `${f.seats[f.event.seat].name}: ${describe(f.event)}`;
    const most = Math.max(...f.net);
    return most > 0 ? `${f.seats[f.net.indexOf(most)].name} WINS ${chips(most)}` : "SPLIT POT";
  }

  // Returns how many beats to hold this frame: results stay up longer.
  function show(f) {
    draw(f);
    $("live-hand").textContent = `HAND ${f.hand} OF 200, BLINDS ${f.blinds.join("/")}`;
    $("live-street").textContent = f.net ? "HAND OVER" : f.street.toUpperCase();
    $("live-left").textContent = `${f.left} PLAYERS LEFT`;
    $("live-event").textContent = headline(f);
    $("live-tally").textContent = `TOURNAMENTS ${f.played}`;
    if (f.avg_prize !== null) $("live-prize").textContent = `AVERAGE PRIZE ${f.avg_prize.toFixed(1)}`;
    if (f.decision) showLive(f.decision);
    return f.place ? 4 : f.net ? 2 : 1;
  }

  async function step() {
    if (busy) return;
    busy = true;
    clearTimeout(timer);
    let beats = 1;
    try {
      beats = show(await call("sng", "step"));
    } catch (e) {
      console.error(e);
      setPlaying(false);
      $("live-event").textContent = "SOMETHING WENT WRONG. PRESS PLAY FOR A NEW TABLE.";
      await call("sng", "new");
    }
    busy = false;
    schedule((900 * beats) / speed);
  }
  function schedule(ms) {
    clearTimeout(timer);
    if (playing && visible && !document.hidden) timer = setTimeout(step, ms);
  }
  function setPlaying(on) {
    playing = on;
    $("live-play").textContent = on ? "[PAUSE]" : "[PLAY]";
    schedule(0);
  }

  $("live-play").onclick = () => setPlaying(!playing);
  $("live-next").onclick = () => {
    setPlaying(false);
    step();
  };
  const speeds = [...document.querySelectorAll("#live [data-speed]")];
  for (const b of speeds) {
    b.onclick = () => {
      speed = Number(b.dataset.speed);
      speeds.forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      schedule(0);
    };
  }

  return async function start() {
    await call("sng", "new");
    $("live-play").disabled = $("live-next").disabled = false;
    $("live-event").textContent = "READY";
    new IntersectionObserver(([e]) => {
      visible = e.isIntersecting;
      schedule(0);
    }).observe($("live"));
    document.addEventListener("visibilitychange", () => schedule(0));
    setPlaying(!matchMedia("(prefers-reduced-motion: reduce)").matches);
  };
}
