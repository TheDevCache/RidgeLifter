/** Tiny DOM helpers: no framework, the panels are small. */

type Child = Node | string | number | null | undefined | false;

export function h<K extends keyof HTMLElementTagNameMap>(tag: K, attrs: Record<string, any> = {}, ...children: Child[]): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2).toLowerCase(), v as EventListener);
    else if (k in el && k !== "list") (el as any)[k] = v;
    else el.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of children) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

export function clear(el: Element): void {
  while (el.firstChild) el.removeChild(el.firstChild);
}

export function toast(msg: string, kind: "info" | "error" = "info", ms = 5000): void {
  const box = document.getElementById("toasts")!;
  const t = h("div", { class: `toast ${kind}` }, msg);
  box.append(t);
  setTimeout(() => t.remove(), ms);
}

export function timeText(t: number): string {
  const d = new Date(t * 1000);
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

export function debounce<T extends (...a: any[]) => void>(fn: T, ms: number): T {
  let id: number | undefined;
  return ((...a: any[]) => {
    window.clearTimeout(id);
    id = window.setTimeout(() => fn(...a), ms);
  }) as T;
}

/** A small inline modal form (never window.prompt: browser dialogs block automation). */
export function modal(title: string, fields: { name: string; label: string; value?: string; type?: "text" | "number" | "select"; options?: string[] }[], okText: string): Promise<Record<string, string> | null> {
  const box = document.getElementById("modal")!;
  return new Promise((resolve) => {
    clear(box);
    const inputs: Record<string, HTMLInputElement | HTMLSelectElement> = {};
    const form = h("form", { class: "modalbox" });
    form.append(h("h3", {}, title));
    for (const f of fields) {
      let inp: HTMLInputElement | HTMLSelectElement;
      if (f.type === "select") {
        inp = h("select", { name: f.name }, ...(f.options ?? []).map((o) => h("option", { value: o, selected: o === f.value }, o)));
      } else inp = h("input", { name: f.name, type: f.type ?? "text", value: f.value ?? "" });
      inputs[f.name] = inp;
      form.append(h("label", { class: "mrow" }, h("span", {}, f.label), inp));
    }
    const close = (v: Record<string, string> | null) => {
      box.hidden = true;
      clear(box);
      resolve(v);
    };
    form.append(
      h("div", { class: "mbtns" },
        h("button", { type: "button", onclick: () => close(null) }, "Cancel"),
        h("button", { type: "submit", class: "primary" }, okText),
      ),
    );
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      close(Object.fromEntries(Object.entries(inputs).map(([k, v]) => [k, v.value])));
    });
    box.append(form);
    box.hidden = false;
    (Object.values(inputs)[0] as HTMLElement | undefined)?.focus();
  });
}
