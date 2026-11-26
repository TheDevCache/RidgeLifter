/** v8 A3: the controls, in one place. The README lists the same ones. */
import { call } from "./api";
import { clear, h } from "./dom";
import { appVersion, setAppVersion } from "./errorbox";

export const CONTROLS: [string, string][] = [
  ["Right-drag, or middle-drag", "pan the map (2D and 3D)"],
  ["Mouse wheel", "zoom"],
  ["Left-drag (Select tool)", "move a vertex, node or handle; on empty map it draws a selection box (Shift adds to the selection)"],
  ["Left-drag (3D view)", "orbit; Shift + left-drag changes the vertical exaggeration"],
  ["Click", "select a layer or an edge; with a drawing tool, add a point (double-click finishes)"],
  ["Arrow keys", "pan"],
  ["+ and -", "zoom"],
  ["F", "fit the whole map in the window (Freehand is Shift+F)"],
  ["Alt + hover", "why the ground has this height (the layer stack at that point)"],
  ["Ctrl+Z, Ctrl+Shift+Z", "undo, redo"],
  ["Esc", "cancel drawing, back to Select"],
  ["Labels (top bar)", "all, only the selected layer's, or none; pointing at a note shows it in full"],
];

export function showHelp(): void {
  const box = document.getElementById("modal")!;
  clear(box);
  const close = () => {
    box.hidden = true;
    clear(box);
  };
  box.append(
    h("div", { class: "modalbox helpbox" },
      h("h3", {}, "Controls"),
      h("table", { class: "helptable" }, ...CONTROLS.map(([k, v]) => h("tr", {}, h("td", { class: "k" }, k), h("td", {}, v)))),
      h("h3", {}, "About"),
      h("p", { class: "about", "data-k": "about" }, `RidgeLifter ${appVersion()}. A terrain generator for soaring-flight games. Licensed under the GNU Affero General Public License v3.0 or later; what you make with it is yours.`),
      h("div", { class: "mbtns" }, h("button", { class: "primary", onclick: close }, "Close")),
    ),
  );
  box.hidden = false;
}

/** The version the engine reports (project info), kept for the About box and the error dialog. */
export async function loadVersion(): Promise<void> {
  try {
    const info = await call<{ ridgelifter_version?: string }>("project", { action: "info" });
    if (info.ridgelifter_version) setAppVersion(info.ridgelifter_version);
  } catch {
    /* the engine is not up yet: the About box says "unknown" */
  }
}
