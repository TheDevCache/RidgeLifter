/** A handful of preset colours for notes (markup), instead of a full colour picker. */
import { h } from "./dom";
import { S } from "./store";

const FALLBACK: { name: string; hex: string }[] = [
  { name: "red", hex: "#ff3b6b" }, { name: "orange", hex: "#ff9f1c" }, { name: "yellow", hex: "#ffd23f" }, { name: "lime", hex: "#a8e05f" },
  { name: "green", hex: "#35c47a" }, { name: "teal", hex: "#2ec4b6" }, { name: "cyan", hex: "#4fd8f0" }, { name: "blue", hex: "#35a7ff" },
  { name: "indigo", hex: "#5b6bff" }, { name: "purple", hex: "#9b6bff" }, { name: "magenta", hex: "#e255d8" }, { name: "pink", hex: "#ff8fb8" },
  { name: "brown", hex: "#a9744f" }, { name: "white", hex: "#ffffff" }, { name: "grey", hex: "#8a8f98" }, { name: "black", hex: "#1b1d22" },
];
/** The 16 presets: served by the engine in the schema (one palette for the editor and the agent), with a built-in copy for an old engine. */
export const markupPalette = (): { name: string; hex: string }[] => (S.schema?.markup_palette?.length ? S.schema.markup_palette : FALLBACK);

const same = (a: string, b: string) => a.toLowerCase() === b.toLowerCase();

/** The last few custom colours, per viewer (browser storage, which may be unavailable: then they last for this page load). */
const CKEY = "ridgelifter.customColours";
let customMem: string[] = [];
export function customColours(): string[] {
  try {
    const v = JSON.parse(localStorage.getItem(CKEY) || "[]");
    if (Array.isArray(v)) return v.filter((x) => typeof x === "string").slice(0, 6);
  } catch {
    /* fall through */
  }
  return customMem;
}
function rememberCustom(hex: string): void {
  if (markupPalette().some((c) => same(c.hex, hex))) return;
  const next = [hex, ...customColours().filter((x) => !same(x, hex))].slice(0, 6);
  customMem = next;
  try {
    localStorage.setItem(CKEY, JSON.stringify(next));
  } catch {
    /* ignore */
  }
}

/** A grid of round colour buttons: the presets, then the remembered custom colours, then a "Custom…" swatch (the browser's colour input). `cur` is highlighted. */
export function paletteRow(cur: string, onPick: (hex: string) => void, extraClass = ""): HTMLElement {
  const row = h("div", { class: `palette ${extraClass}`.trim() });
  const mk = (hex: string, title: string): HTMLElement => {
    const b: HTMLElement = h("button", {
      type: "button", class: `pal${same(hex, cur) ? " on" : ""}`, title, "data-colour": hex, style: { background: hex },
      onclick: (e: Event) => {
        e.stopPropagation();
        row.querySelectorAll(".pal").forEach((x) => x.classList.toggle("on", x === b));
        onPick(hex);
      },
    });
    return b;
  };
  row.append(...markupPalette().map((c) => mk(c.hex, c.name)));
  const customs = customColours();
  if (customs.length) row.append(h("span", { class: "palsep" }), ...customs.map((c) => mk(c, `custom ${c}`)));
  const input = h("input", { type: "color", class: "palcustom", value: /^#[0-9a-f]{6}$/i.test(cur) ? cur : "#ff3b6b", onclick: (e: Event) => e.stopPropagation(),
    onchange: (e: Event) => {
      const hex = (e.target as HTMLInputElement).value;
      rememberCustom(hex);
      row.querySelectorAll(".pal").forEach((x) => x.classList.remove("on"));
      onPick(hex);
    } }) as HTMLInputElement;
  row.append(h("button", { type: "button", class: "palmore", title: "pick any colour (the last few you use are kept here)", onclick: (e: Event) => { e.stopPropagation(); input.click(); } }, "Custom…"), input);
  return row;
}

let openPop: HTMLElement | null = null;
function closePop(): void {
  openPop?.remove();
  openPop = null;
  document.removeEventListener("mousedown", outside, true);
}
function outside(e: Event): void {
  if (openPop && !openPop.contains(e.target as Node)) closePop();
}

/** A small round swatch showing `cur`; clicking it opens the preset colours just under it. */
export function paletteButton(cur: string, onPick: (hex: string) => void, title: string): HTMLElement {
  const b = h("button", {
    type: "button", class: "colourbtn", title, style: { background: cur },
    onclick: (e: Event) => {
      e.stopPropagation();
      if (openPop) { closePop(); return; }
      const r = b.getBoundingClientRect();
      const pop = h("div", { class: "palettepop", style: { left: `${Math.round(r.left)}px`, top: `${Math.round(r.bottom + 4)}px` } },
        paletteRow(cur, (hex) => { closePop(); onPick(hex); }));
      document.body.append(pop);
      openPop = pop;
      document.addEventListener("mousedown", outside, true);
    },
  });
  return b;
}
