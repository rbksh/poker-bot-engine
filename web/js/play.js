// Exhibit A: you against the bot. Python decides what is legal; this only offers those choices.
import { chips, createTable, describe, el } from "./table.js";
import { reviewHand } from "./why.js";

const $ = (id) => document.getElementById(id);
const pause = (ms) => new Promise((r) => setTimeout(r, ms));
const signed = (x) => (x > 0 ? "+" : "") + chips(x);

export function setupPlay(call) {
  const draw = createTable($("play-table"), 2);
  const buttons = Object.fromEntries(
    [...document.querySelectorAll("#play-controls [data-act]")].map((b) => [b.dataset.act, b]));
  const range = $("play-range");
  const amount = $("play-amount");
  let legal = null;
  let last = null;
  const say = (t) => { $("play-status").textContent = t; };

  function offer(names) {
    for (const [name, b] of Object.entries(buttons)) {
      b.hidden = !names.includes(name);
      b.disabled = false;
    }
    $("play-sizing").hidden = !names.includes("raise");
  }
  function lock() {
    for (const b of Object.values(buttons)) b.disabled = true;
  }

  function setAmount(x) {
    const v = Math.round(Math.min(Math.max(x || 0, legal.min_raise_to), legal.max_raise_to));
    range.value = amount.value = v;
    buttons.raise.textContent = v >= legal.max_raise_to ? "ALL-IN" : `RAISE TO ${chips(v)}`;
  }
  // A raise of a fraction of the pot, sized after calling.
  function potRaise(fraction) {
    const level = Math.max(...last.seats.map((s) => s.bet));
    return level + fraction * (last.pot + legal.call_amount);
  }

  function log(street, text) {
    const box = $("play-log");
    const li = el("li");
    li.append(el("span", "", street.toUpperCase()), el("span", "", text));
    box.append(li);
    box.scrollTop = box.scrollHeight;
  }

  function show(f) {
    draw(f);
    const over = f.result !== undefined;
    $("play-hand").textContent = `HAND ${f.hand}`;
    $("play-street").textContent = over ? "HAND OVER" : f.street.toUpperCase();
    const ev = f.event;
    log(ev.street, ev.kind === "post" ? "BLINDS 50 AND 100" : `${f.seats[ev.seat].name}: ${describe(ev)}`);
    last = f;
  }

  async function run(request) {
    lock();
    say("THE BOT IS THINKING");
    try {
      const out = await request;
      for (const [i, f] of out.frames.entries()) {
        if (i) await pause(550);
        show(f);
      }
      if (out.done) finish(out);
      else ask(out.legal);
    } catch (e) {
      console.error(e);
      await call("duel", "new");
      offer(["deal"]);
      say("SOMETHING WENT WRONG, SO THE MATCH WAS RESTARTED. PRESS DEAL.");
    }
  }

  function ask(L) {
    legal = L;
    const names = [];
    if (L.can_fold) names.push("fold");
    if (L.can_check) names.push("check");
    if (L.call_amount > 0) names.push("call");
    if (L.max_raise_to > 0) names.push("raise");
    buttons.call.textContent = `CALL ${chips(L.call_amount)}`;
    if (L.max_raise_to > 0) {
      range.min = amount.min = L.min_raise_to;
      range.max = amount.max = L.max_raise_to;
      setAmount(potRaise(0.5));
    }
    offer(names);
    say("YOUR TURN");
  }

  function finish(out) {
    const f = out.frames.at(-1);
    const r = f.result;
    say((r > 0 ? `YOU WIN ${chips(r)}` : r < 0 ? `YOU LOSE ${chips(-r)}` : "SPLIT POT") + (f.showdown ? " AT SHOWDOWN" : ""));
    $("play-tally").textContent = `HANDS ${out.hands}`;
    $("play-net").textContent = `YOUR NET: ${signed(out.net)}`;
    buttons.deal.textContent = "DEAL NEXT HAND";
    offer(["deal"]);
    reviewHand(f.hand, out.thoughts);
  }

  buttons.deal.onclick = () => {
    $("play-log").replaceChildren();
    run(call("duel", "deal"));
  };
  for (const a of ["fold", "check", "call"]) buttons[a].onclick = () => run(call("duel", "act", a));
  buttons.raise.onclick = () => {
    setAmount(Number(amount.value));
    run(call("duel", "act", "raise", Number(amount.value)));
  };
  range.oninput = () => setAmount(Number(range.value));
  amount.onchange = () => setAmount(Number(amount.value));
  for (const b of document.querySelectorAll("#play-sizing [data-size]")) {
    b.onclick = () => setAmount(b.dataset.size === "all" ? legal.max_raise_to : potRaise(Number(b.dataset.size)));
  }

  return async function start() {
    await call("duel", "new");
    offer(["deal"]);
    say("READY. PRESS DEAL.");
  };
}
