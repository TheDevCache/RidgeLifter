// v8 E7: an error a stranger can report. An internal error (the engine's, or the editor's own) shows "Something went wrong", where the log file is, and a "Copy details" button.
// What is copied: the message, the version, the tool call (its name and the NAMES of its arguments, never their values) and the trace. No project content.
import { clear, h } from "./dom";

export interface ErrorInfo {
  message: string;
  trace?: string;
  log?: string; // the engine's log file
  tool?: string;
  argKeys?: string[];
  where?: string; // "engine" | "editor"
}

let version = "unknown";
let showing = false;

export function setAppVersion(v: string): void {
  version = v;
}

export function appVersion(): string {
  return version;
}

/** The text "Copy details" puts on the clipboard. */
export function detailsText(e: ErrorInfo): string {
  return [
    `RidgeLifter ${version}`,
    `where: ${e.where ?? "editor"}`,
    e.tool ? `tool call: ${e.tool}(${(e.argKeys ?? []).join(", ")})` : "",
    `message: ${e.message}`,
    e.log ? `log file: ${e.log}` : "",
    e.trace ? `trace:\n${e.trace}` : "",
  ]
    .filter(Boolean)
    .join("\n");
}

export function reportError(e: ErrorInfo): void {
  if (showing) return; // one dialog at a time: a second error is usually the same one again
  const box = document.getElementById("modal");
  if (!box) return;
  showing = true;
  const text = detailsText(e);
  const close = () => {
    box.hidden = true;
    clear(box);
    showing = false;
  };
  const status = h("span", { class: "dim", "data-k": "copystatus" }, "");
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      status.textContent = "copied";
    } catch {
      // no clipboard permission: select the text so Ctrl+C works
      const ta = box.querySelector("textarea") as HTMLTextAreaElement | null;
      ta?.select();
      status.textContent = "press Ctrl+C to copy";
    }
  };
  clear(box);
  box.append(
    h("div", { class: "modalbox helpbox errorbox", "data-k": "errorbox" },
      h("h3", {}, "Something went wrong"),
      h("p", {}, e.message),
      e.log ? h("p", { class: "dim" }, `The log file is ${e.log}`) : null,
      h("textarea", { readonly: true, rows: "8", class: "errtext" }, text),
      h("div", { class: "mbtns" }, status, h("button", { "data-k": "copydetails", onclick: () => void copy() }, "Copy details"), h("button", { class: "primary", onclick: close }, "Close")),
    ),
  );
  box.hidden = false;
}

/** Catch what nothing else caught: an error thrown in the editor itself. */
export function initErrorHandlers(): void {
  window.addEventListener("error", (ev) => {
    if (ev.message?.includes("ResizeObserver")) return; // browsers report this one harmlessly
    reportError({ message: ev.message || "an error in the editor", trace: ev.error?.stack, where: "editor" });
  });
  window.addEventListener("unhandledrejection", (ev) => {
    const r = ev.reason as { name?: string; message?: string; stack?: string; kind?: string } | undefined;
    if (r?.name === "AbortError" || r?.kind) return; // a cancelled request, or an engine error that api.ts already handled
    reportError({ message: r?.message ?? String(ev.reason), trace: r?.stack, where: "editor" });
  });
}
