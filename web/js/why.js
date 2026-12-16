// Exhibit C: prints the reasoning recorded by the bot's own telemetry for one decision.
import { card, chips, el } from "./table.js";

const $ = (id) => document.getElementById(id);
const TABLE_ACTIONS = ["FOLD", "CALL", "RAISE", "ALL-IN"];
const SPOTS = {
  rfi: "nobody has raised", vs_open: "facing a raise", vs_3bet: "facing a re-raise",
  vs_open_3bet: "facing a raise and a re-raise", vs_4bet: "facing a fourth bet",
};

// Solver actions are (kind, chips put in); kinds are fold, check/call, bet/raise, all-in.
const solverLabel = ([kind, amount]) =>
  kind === 0 ? "FOLD" : kind === 1 ? (amount > 0 ? `CALL ${chips(amount)}` : "CHECK")
    : kind === 2 ? `PUT IN ${chips(amount)}` : `ALL-IN ${chips(amount)}`;

// -> [explanation, rows of [label, share 0..1, text]]
function explain(d) {
  const share = (label, x) => [label, x, `${Math.round(100 * x)}%`];
  switch (d.path) {
    case "mccfr":
      return [`Solved live by self-play across ${d.nodes.toLocaleString("en-US")} decision points, then picked at random with these odds.`,
        d.acts.map((a, i) => share(solverLabel(a), d.probs[i]))];
    case "table":
      return [`Looked up in the preflop table: ${d.pos === "HU_SB" ? "on the button" : `seated ${d.pos}`}, ${SPOTS[d.sit] ?? d.sit}.`,
        d.probs.map((p, i) => share(TABLE_ACTIONS[i], p))];
    case "allin_call":
      return [`All-in decision: continue only if the chance of winning beats the price${d.icm ? ", counted in prize money" : ""}.`,
        [share("WINS", d.eq), share("NEEDS", d.req)]];
    case "multiway": {
      const rows = [share("WINS", d.eq)];
      if (d.req !== undefined) rows.push(share("NEEDS", d.req));
      return ["Several opponents: weighs its chance of winning against the price of staying in.", rows];
    }
    case "pushfold": {
      const top = Math.max(d.ev_shove, d.ev_fold, 1e-9);
      const value = (label, x) => [label, x / top, x.toFixed(d.icm ? 2 : 0)];
      return [`Short stack: all-in or fold, whichever is worth more ${d.icm ? "prize money" : "chips"}.`,
        [value("ALL-IN VALUE", d.ev_shove), value("FOLD VALUE", d.ev_fold)]];
    }
    case "runout":
      return ["The opponent is all-in, so there is nothing left to decide.", []];
    default:
      return ["Something went wrong, so the failsafe chose the safe action.", []];
  }
}

function render(d) {
  const sep = el("span", "sep", d.board.length ? "ON" : "BEFORE THE FLOP");
  $("why-cards").replaceChildren(...d.hole.map(card), sep, ...d.board.map(card));
  const [text, rows] = explain(d);
  $("why-method").textContent = text;
  $("why-bars").replaceChildren(...rows.map(([label, x, value]) => {
    const row = el("div");
    const track = el("span", "track");
    const fill = el("i");
    fill.style.width = `${100 * Math.max(0, Math.min(1, x))}%`;
    track.append(fill);
    row.append(el("span", "", label), track, el("span", "pct", value));
    return row;
  }));
  $("why-chose").textContent = `CHOSE: ${d.action === "raise" ? `RAISE TO ${chips(d.amount)}` : d.action.toUpperCase()}`;
  $("why-time").textContent = `TOOK ${Math.round(d.ms)} MS`;
  $("why-raw").textContent = JSON.stringify(d);
}

let pinned = false;

// Decisions from the tournament stream in, unless a hand you played is being reviewed.
export function showLive(d) {
  if (pinned) return;
  $("why-source").textContent = "FROM THE TOURNAMENT";
  render(d);
}

export function reviewHand(hand, thoughts) {
  if (!thoughts.length) return;
  pinned = true;
  const buttons = thoughts.map((d, i) => {
    const b = el("button", "t", `[${i + 1}]`);
    b.type = "button";
    b.setAttribute("aria-label", `Decision ${i + 1}, ${d.street}`);
    b.onclick = () => select(i);
    return b;
  });
  const live = el("button", "t", "[FOLLOW TOURNAMENT]");
  live.type = "button";
  live.onclick = () => {
    pinned = false;
    $("why-source").textContent = "FOLLOWING THE TOURNAMENT";
    $("why-pick").replaceChildren();
  };
  function select(i) {
    buttons.forEach((b, j) => b.setAttribute("aria-pressed", String(i === j)));
    render(thoughts[i]);
  }
  $("why-source").textContent = `FROM YOUR HAND ${hand}`;
  $("why-pick").replaceChildren(...buttons, live);
  select(thoughts.length - 1);
}
