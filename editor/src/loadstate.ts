// v8 A2: a picture or mesh that does not arrive says so, and is asked for again. One small badge per view ("loading…", "retrying (why)", or the error).
//
// The engine can be busy for a minute (a render, an export). A request that fails or takes too long is not the end: it is asked for again after 1, 2, 4 and 8 s, then every 15 s,
// for as long as it is still the one wanted (the document version has not moved on).

export type ViewName = "2d" | "3d";

const TEXT: Record<ViewName, string> = { "2d": "", "3d": "" };
const KIND: Record<ViewName, string> = { "2d": "", "3d": "" };

export const RETRY_DELAYS_S = [1, 2, 4, 8, 15];
export const REQUEST_TIMEOUT_MS = 30000;

function host(view: ViewName): HTMLElement | null {
  return document.getElementById(view === "2d" ? "map" : "view3d");
}

/** Show (or clear, with kind "") the badge of a view. The text is also kept for tests: window.__ig.badges(). */
export function badge(view: ViewName, kind: "" | "loading" | "retry" | "error", text = ""): void {
  TEXT[view] = kind ? text : "";
  KIND[view] = kind;
  const h = host(view);
  if (!h) return;
  const id = `badge-${view}`;
  let el = document.getElementById(id);
  if (!kind) {
    if (el) el.hidden = true;
    return;
  }
  if (!el) {
    el = document.createElement("div");
    el.id = id;
    el.className = "loadbadge";
    h.appendChild(el);
  }
  el.hidden = false;
  el.dataset.kind = kind;
  el.textContent = text;
}

export function badges(): Record<ViewName, { kind: string; text: string }> {
  return { "2d": { kind: KIND["2d"], text: TEXT["2d"] }, "3d": { kind: KIND["3d"], text: TEXT["3d"] } };
}

export function sleep(ms: number): Promise<void> {
  return new Promise((r) => window.setTimeout(r, ms));
}

/** An AbortSignal that fires when `ctrl` aborts or after the timeout. */
export function withTimeout(ctrl: AbortController, ms = REQUEST_TIMEOUT_MS): { signal: AbortSignal; done: () => void } {
  const t = window.setTimeout(() => ctrl.abort(new DOMException("no answer within 30 s", "TimeoutError")), ms);
  return { signal: ctrl.signal, done: () => window.clearTimeout(t) };
}

function why(e: unknown): string {
  const m = e instanceof Error ? e.message : String(e);
  return m.length > 90 ? `${m.slice(0, 87)}…` : m;
}

/**
 * Run `attempt` until it gives a value, showing the badge. `wanted()` says whether the answer is still wanted: when it turns false the loop ends with null and the badge is left to
 * whoever wanted something else. `attempt` gets an AbortSignal (30 s timeout); an error or a null from it means "try again".
 */
export async function retrying<T>(view: ViewName, label: string, attempt: (signal: AbortSignal) => Promise<T | null>, wanted: () => boolean, ctrlOf?: (c: AbortController) => void): Promise<T | null> {
  let n = 0;
  badge(view, "loading", `loading ${label}…`);
  while (wanted()) {
    const ctrl = new AbortController();
    ctrlOf?.(ctrl);
    const to = withTimeout(ctrl);
    let reason = "";
    try {
      const got = await attempt(to.signal);
      to.done();
      if (!wanted()) return null;
      if (got !== null) {
        badge(view, "");
        return got;
      }
      reason = "the engine did not give it";
    } catch (e) {
      to.done();
      if (!wanted()) return null;
      reason = why(e);
    }
    const delay = RETRY_DELAYS_S[Math.min(n, RETRY_DELAYS_S.length - 1)];
    n += 1;
    badge(view, "retry", `${label}: retrying in ${delay} s (${reason})`);
    await sleep(delay * 1000);
    if (wanted()) badge(view, "loading", `loading ${label}…`);
  }
  return null;
}
