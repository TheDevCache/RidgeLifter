import ImageLayer from "ol/layer/Image";
import ImageStatic from "ol/source/ImageStatic";
import { call, ApiError } from "./api";
import { debounce, h, toast } from "./dom";
import { getMap } from "./map";
import { S, changed, onChange } from "./store";

/** The Flying tab: the 8-direction soaring check, its thresholds, and a map overlay for one direction. */

interface DirResult {
  direction: string;
  wind_from_deg: number;
  ok: boolean;
  missing: string[];
  faces: { count: number; total_length_m: number; best: { length_m: number; rise_m: number; aspect_deg: number } | null };
  launches: { count: number };
  landings: { count: number; flat_areas: number; best_flat_area: { length_m: number; width_m: number; lee_fraction: number } | null };
  lee_percent_of_land: number;
}
interface Check {
  ok: boolean;
  directions: DirResult[];
  config: Record<string, number | boolean>;
  failed_directions: string[];
  how_to_tag: string;
  launch_places: unknown[];
  landing_places: unknown[];
}

const FIELDS: [string, string, string][] = [
  ["face_aspect_tol_deg", "Face within ° of wind", "a slope faces the wind when its downhill bearing is within this of where the wind comes from"],
  ["slope_min_deg", "Face slope min °", "gentlest slope of a soarable face"],
  ["slope_max_deg", "Face slope max °", "steepest slope of a soarable face"],
  ["min_rise_m", "Face rise min m", "a face must rise at least this"],
  ["min_length_m", "Face length min m", "a face must be at least this long across the wind"],
  ["launch_tol_deg", "Launch within °", "a launch must face the wind within this"],
  ["landing_slope_max_deg", "Landing slope max °", "flat enough to land on"],
  ["landing_min_length_m", "Landing length min m", "a landing field is at least this long"],
  ["landing_min_width_m", "Landing width min m", "and this wide"],
  ["lee_angle_deg", "Lee angle °", "upwind terrain higher than this elevation angle shelters a cell"],
  ["lee_range_m", "Lee range m", "how far upwind the shelter looks"],
];

let result: Check | null = null;
let busy = false;
let error = "";
let overlayDir: string | null = null;
let overlayLayer: ImageLayer<ImageStatic> | null = null;
let overlayTok = 0;
let panelVisible = false;

async function run(): Promise<void> {
  if (busy) return;
  busy = true;
  error = "";
  changed("flying");
  try {
    result = await call<Check>("check", { kinds: ["soaring"] });
  } catch (e) {
    error = e instanceof ApiError ? e.message : String(e);
  }
  busy = false;
  changed("flying");
  if (overlayDir) void loadOverlay();
}

const rerun = debounce(() => void run(), 400);

async function loadOverlay(): Promise<void> {
  const m = getMap();
  const dir = overlayDir;
  if (!m) return;
  const tok = ++overlayTok;
  if (!dir) {
    if (overlayLayer) m.removeLayer(overlayLayer);
    overlayLayer = null;
    return;
  }
  try {
    const r = await fetch(`/api/soaring/overlay.png?dir=${dir}&size=1024&v=${S.version}`);
    if (!r.ok || tok !== overlayTok) return;
    const extent = JSON.parse(r.headers.get("X-Image-Extent") ?? "null");
    if (!extent) return;
    const url = URL.createObjectURL(await r.blob());
    const src = new ImageStatic({ url, imageExtent: extent, projection: m.getView().getProjection() });
    const layer = new ImageLayer({ source: src, zIndex: 3, opacity: 0 });
    const done = () => {
      window.setTimeout(() => URL.revokeObjectURL(url), 3000);
      if (tok !== overlayTok) {
        m.removeLayer(layer);
        return;
      }
      layer.setOpacity(0.75);
      const old = overlayLayer;
      overlayLayer = layer;
      if (old) m.removeLayer(old);
    };
    src.once("imageloadend", done);
    src.once("imageloaderror", () => m.removeLayer(layer));
    m.addLayer(layer);
  } catch {
    /* the overlay is a convenience */
  }
}

function setOverlay(dir: string | null): void {
  overlayDir = dir;
  void loadOverlay();
  changed("flying");
}

async function setConfig(changes: Record<string, unknown>): Promise<void> {
  try {
    await call("project", { action: "world", args: { soaring: changes }, reason: "flying check settings" });
  } catch (e) {
    toast(e instanceof ApiError ? e.message : String(e), "error", 7000);
  }
}

export function flyingCount(): string {
  if (!result) return "?";
  return `${result.directions.filter((d) => d.ok).length}/${result.directions.length}`;
}

export function flyingPanel(): HTMLElement {
  panelVisible = true;
  const box = h("div", { class: "feed flying" });
  if (!result && !busy && !error) void run();
  const cfg = result?.config ?? {};
  box.append(
    h("div", { class: "mkfilter" },
      h("button", { id: "fly-run", class: "primary", onclick: () => void run() }, busy ? "Checking…" : "Check flying"),
      h("label", { title: "when on, every direction that fails adds a warning" },
        h("input", { type: "checkbox", id: "fly-enabled", checked: Boolean(cfg.enabled), onchange: (e: Event) => void setConfig({ enabled: (e.target as HTMLInputElement).checked }) }), " warn on the Warnings tab"),
      h("span", { class: "dim" }, "Wind direction = where the wind blows FROM. Tag a launch or landing by grouping its layer 'launch' / 'landing', or with a pin (props.tag, props.facing_deg)."),
    ),
  );
  if (error) box.append(h("div", { class: "hint err" }, error));
  if (result) {
    const t = h("table", { class: "flytab", id: "fly-table" });
    t.append(h("tr", {}, ...["Wind from", "", "Face", "Launch", "Landing", "Lee", "Missing", "Map"].map((x) => h("th", {}, x))));
    for (const d of result.directions) {
      const b = d.faces.best;
      const lf = d.landings.best_flat_area;
      t.append(
        h("tr", { class: d.ok ? "ok" : "bad", "data-dir": d.direction },
          h("td", {}, `${d.direction} ${d.wind_from_deg.toFixed(0)}°`),
          h("td", { class: "mark" }, d.ok ? "✓" : "✗"),
          h("td", { title: b ? `best: ${b.length_m} m long, ${b.rise_m} m rise, faces ${b.aspect_deg}°` : "no soarable face" }, b ? `${d.faces.count} · ${Math.round(b.length_m)} m × ${Math.round(b.rise_m)} m` : "none"),
          h("td", {}, String(d.launches.count)),
          h("td", { title: lf ? `best flat area ${lf.length_m} × ${lf.width_m} m, ${Math.round(lf.lee_fraction * 100)}% in the lee` : "" }, `${d.landings.count} (${d.landings.flat_areas} flat)`),
          h("td", {}, `${d.lee_percent_of_land.toFixed(0)}%`),
          h("td", { class: "dim" }, d.missing.join(", ")),
          h("td", {}, h("button", { class: `mini${overlayDir === d.direction ? " on" : ""}`, "data-overlay": d.direction, title: "show this direction on the map (green face, blue lee, yellow landing area)", onclick: () => setOverlay(overlayDir === d.direction ? null : d.direction) }, overlayDir === d.direction ? "hide" : "show")),
        ),
      );
    }
    box.append(t);
    const grid = h("div", { class: "flycfg", id: "fly-config" });
    for (const [k, label, tip] of FIELDS) {
      grid.append(
        h("label", { title: tip }, label,
          h("input", { type: "number", "data-cfg": k, value: String(cfg[k] ?? ""), step: "any", onchange: (e: Event) => { const v = Number((e.target as HTMLInputElement).value); if (Number.isFinite(v)) void setConfig({ [k]: v }); } })),
      );
    }
    grid.append(h("button", { class: "mini", title: "restore the default thresholds", onclick: () => void setConfig(Object.fromEntries(FIELDS.map(([k]) => [k, null]))) }, "reset thresholds"));
    box.append(grid);
  }
  return box;
}

export function flyingLeft(): void {
  panelVisible = false;
}

export function initFlying(): void {
  onChange((what) => {
    // the numbers follow the document while the tab is open (debounced: an edit storm runs the check once)
    if (what.has("project") && panelVisible) rerun();
  });
}

