// Draws the poker table from a frame. Holds no game rules: it only shows what Python sent.
const RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"];
const SUITS = ["♣︎", "♦︎", "♥︎", "♠︎"];
const SUIT_NAMES = ["clubs", "diamonds", "hearts", "spades"];

export const chips = (x) => Math.round(x).toLocaleString("en-US");

export function el(tag, cls = "", text = "") {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== "") e.textContent = text;
  return e;
}

// `id` is 0..51 (rank * 4 + suit), "back" for a hidden card, or null for an empty slot.
export function card(id) {
  if (id === null) return el("span", "cd slot");
  if (id === "back") return el("span", "cd back");
  const c = el("span", "cd", RANKS[id >> 2]);
  c.append(el("i", "", SUITS[id & 3]));
  c.setAttribute("role", "img");
  c.setAttribute("aria-label", `${RANKS[id >> 2]} of ${SUIT_NAMES[id & 3]}`);
  return c;
}

// Redraw a row of cards only when it changed, so the deal animation plays once per card.
function setCards(box, ids) {
  const now = JSON.stringify(ids);
  if (box.dataset.ids === now) return;
  const old = JSON.parse(box.dataset.ids ?? "[]");
  box.dataset.ids = now;
  box.replaceChildren(...ids.map((id, i) => {
    const c = card(id);
    if (id !== null && id !== old[i]) c.classList.add("new");
    return c;
  }));
}

const VERBS = { post: "BLIND", check: "CHECK", call: "CALL", bet: "BET", raise: "RAISE TO", allin: "ALL-IN", fold: "FOLD" };

export function describe(ev) {
  if (ev.kind === "check" || ev.kind === "fold") return VERBS[ev.kind];
  return `${VERBS[ev.kind]} ${chips(ev.amount)}`;
}

export function createTable(fig, seats) {
  const board = el("div", "board");
  const pot = el("div", "", "POT 0");
  const center = el("div", "center");
  center.append(board, pot);
  fig.append(el("div", "felt"), center);
  setCards(board, [null, null, null, null, null]);

  const views = Array.from({ length: seats }, (_, i) => {
    const s = { root: el("div", "seat") };
    for (const part of ["hole", "who", "meta", "act"]) s.root.append((s[part] = el("div", part)));
    // Seat 0 at the bottom, then clockwise, on an ellipse just inside the figure. A full table
    // is turned half a seat so the top and bottom edges stay open.
    const a = Math.PI / 2 + (2 * Math.PI * (i + (seats > 2 ? 0.5 : 0))) / seats;
    s.root.style.left = `${50 + 41 * Math.cos(a)}%`;
    s.root.style.top = `${50 + 39 * Math.sin(a)}%`;
    fig.append(s.root);
    return s;
  });

  return function update(f) {
    setCards(board, [0, 1, 2, 3, 4].map((i) => f.board[i] ?? null));
    pot.textContent = `POT ${chips(f.pot)}`;
    f.seats.forEach((p, i) => {
      const s = views[i];
      setCards(s.hole, !p.in ? [] : p.hole ?? ["back", "back"]);
      s.who.textContent = p.name + (f.button === i && p.in ? " (D)" : "");
      s.meta.textContent = !p.in ? "OUT" : p.stack <= 0 && !p.folded ? "ALL-IN" : chips(p.stack);
      s.act.textContent = f.event?.seat === i && p.in ? describe(f.event) : p.bet > 0 ? `IN ${chips(p.bet)}` : "";
      s.root.classList.toggle("out", !p.in || p.folded);
      s.root.classList.toggle("turn", f.actor === i);
      s.root.classList.toggle("win", (f.net?.[i] ?? 0) > 0);
    });
  };
}
