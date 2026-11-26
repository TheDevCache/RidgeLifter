// The feature styles of the map (split out of map.ts).
import { Polygon, LineString, Point, MultiPoint } from "ol/geom";
import { Circle as CircleStyle, Fill, RegularShape, Stroke, Style, Text } from "ol/style";
import { S, colourOf } from "./store";
import { midHandles } from "./map";

// ----------------------------------------------------------------------------- styles

export const NET_COLOUR: Record<string, string> = { river: "#4aa8ff", canyon: "#d79a52", path: "#f1e05a" };

const LINE_CACHE = new Map<string, Style[]>(); // v8 A4: a link's look is the same for every link of its layer: one set of Style objects, not a new one per link per frame

export function lineStyle(f: any, res: number): Style[] {
  if (f.get("stroke") || f.get("first")) return buildLineStyle(f, res);
  const lid = f.get("lid") as string;
  const flashAt = S.flash.get(lid);
  if (flashAt !== undefined && performance.now() - flashAt < 1400) return buildLineStyle(f, res);
  const key = `${colourOf(lid, 1)}|${lid === S.selected ? 1 : 0}|${f.get("nkind")}`;
  let st = LINE_CACHE.get(key);
  if (!st) {
    if (LINE_CACHE.size > 2000) LINE_CACHE.clear();
    st = buildLineStyle(f, res);
    LINE_CACHE.set(key, st);
  }
  return st;
}

function buildLineStyle(f: any, res: number): Style[] {
  const lid = f.get("lid") as string;
  const sel = lid === S.selected;
  const g = f.getGeometry() as LineString;
  const styles: Style[] = [];
  if (f.get("stroke")) {
    const col = colourOf(lid, 1);
    styles.push(new Style({ stroke: new Stroke({ color: colourOf(lid, sel ? 0.5 : 0.32), width: Math.max(3, (2 * (f.get("radius") as number)) / res), lineCap: "round", lineJoin: "round" }) }));
    styles.push(new Style({ stroke: new Stroke({ color: col, width: 1, lineDash: [4, 4] }) }));
    return styles;
  }
  const nk = f.get("nkind") as string;
  const col = NET_COLOUR[nk] ?? colourOf(lid, 1);
  const flashAt = S.flash.get(lid);
  if (flashAt !== undefined && performance.now() - flashAt < 1400) styles.push(new Style({ stroke: new Stroke({ color: "rgba(255,255,255,0.9)", width: 9 }) }));
  if (sel) styles.push(new Style({ stroke: new Stroke({ color: "rgba(255,255,255,0.85)", width: 7 }) }));
  styles.push(new Style({ stroke: new Stroke({ color: col, width: sel ? 3.5 : 2.5, lineDash: nk === "path" ? [8, 5] : undefined }) }));
  if (f.get("first")) {
    styles.push(new Style({ geometry: () => new Point(g.getCoordinateAt(0.5)), text: new Text({ text: f.get("name"), font: "12px sans-serif", fill: new Fill({ color: "#fff" }), stroke: new Stroke({ color: "rgba(0,0,0,0.85)", width: 3 }), overflow: true, offsetY: -10 }) }));
  }
  return styles;
}

let deckPattern: CanvasPattern | string | null = null; // a cross-hatch, so a deck reads as "an object", unlike a terrain area
function deckHatch(): CanvasPattern | string {
  if (!deckPattern) {
    const c = document.createElement("canvas");
    c.width = c.height = 10;
    const g = c.getContext("2d");
    if (!g) return "rgba(232,224,200,0.25)";
    g.strokeStyle = "rgba(232,224,200,0.55)";
    g.lineWidth = 1;
    g.beginPath();
    g.moveTo(0, 10); g.lineTo(10, 0); g.moveTo(0, 0); g.lineTo(10, 10);
    g.stroke();
    deckPattern = g.createPattern(c, "repeat") ?? "rgba(232,224,200,0.25)";
  }
  return deckPattern;
}

export function outlineStyle(f: any, res: number): Style[] {
  if (f.get("dwind")) {
    const g = f.getGeometry() as LineString;
    const tip = g.getLastCoordinate();
    return [
      new Style({ stroke: new Stroke({ color: "rgba(0,0,0,0.6)", width: 5 }) }),
      new Style({ stroke: new Stroke({ color: "#ffd23f", width: 2.5 }) }),
      new Style({ geometry: new Point(tip), image: new RegularShape({ points: 3, radius: 9, rotation: f.get("ang") as number, fill: new Fill({ color: "#ffd23f" }), stroke: new Stroke({ color: "#000", width: 1 }) }) }),
    ];
  }
  if (f.get("dgrow") !== undefined) return [new Style({ fill: new Fill({ color: `rgba(217,184,108,${0.04 + 0.38 * (f.get("dgrow") as number)})` }) })];
  if (f.get("dgrowline")) return [new Style({ stroke: new Stroke({ color: "rgba(217,184,108,0.9)", width: 2, lineDash: [6, 5] }) })];
  if (f.get("pline")) {
    const sel = f.get("lid") === S.selected;
    return [new Style({ stroke: new Stroke({ color: "rgba(255,255,255,0.9)", width: sel ? 6 : 4 }) }), new Style({ stroke: new Stroke({ color: colourOf(f.get("lid"), 1), width: sel ? 3 : 2 }) })];
  }
  if (f.get("rcrest")) {
    const sel = f.get("lid") === S.selected;
    return [new Style({ stroke: new Stroke({ color: "rgba(0,0,0,0.65)", width: sel ? 6 : 4 }) }), new Style({ stroke: new Stroke({ color: "#f2e6d0", width: sel ? 3 : 2 }) })];
  }
  if (f.get("lcrest")) {
    const sel = f.get("lid") === S.selected;
    const col = f.get("lkind") === "cliff" ? "#ff9a5c" : "#6fc3ff";
    return [new Style({ stroke: new Stroke({ color: "rgba(0,0,0,0.65)", width: sel ? 6 : 4 }) }), new Style({ stroke: new Stroke({ color: col, width: sel ? 3 : 2, lineDash: f.get("lkind") === "cliff" ? [10, 4] : undefined }) })];
  }
  if (f.get("dcrest")) {
    const sel = f.get("lid") === S.selected;
    const gen = !!f.get("gen");
    return [new Style({ stroke: new Stroke({ color: `rgba(0,0,0,${sel ? 0.65 : 0.35})`, width: sel ? 5 : 3 }) }), new Style({ stroke: new Stroke({ color: gen ? "#e9d28a" : "#fff0b8", width: sel ? 2.5 : 1.5, lineDash: gen ? [9, 5] : undefined }) })];
  }
  if (f.get("rfoot")) {
    const sel = f.get("lid") === S.selected;
    return sel ? [new Style({ stroke: new Stroke({ color: "rgba(232,216,192,0.75)", width: 1.5, lineDash: [3, 5] }) })] : [];
  }
  if (f.get("spot")) {
    const sel = f.get("lid") === S.selected;
    return [new Style({ image: new CircleStyle({ radius: 5, fill: new Fill({ color: "#7be3ff" }), stroke: new Stroke({ color: "#000", width: 1.5 }) }), text: new Text({ text: `${Math.round(f.get("h"))} m`, font: "11px sans-serif", fill: new Fill({ color: "#fff" }), stroke: new Stroke({ color: "rgba(0,0,0,0.85)", width: 3 }), offsetY: -13 }), zIndex: sel ? 4 : 2 })];
  }
  if (f.get("deckjoin")) {
    const how = f.get("deckjoin") as string;
    const bad = how === "missing";
    return [new Style({ stroke: bad ? undefined : new Stroke({ color: how === "meets" ? "#ff9a1f" : "#b57bff", width: 2, lineDash: how === "meets" ? [8, 5] : [2, 5] }), image: bad ? new CircleStyle({ radius: 6, stroke: new Stroke({ color: "#ff3b3b", width: 2 }) }) : undefined, text: new Text({ text: f.get("label") as string, font: "11px sans-serif", fill: new Fill({ color: bad ? "#ff6b6b" : "#ffd9a8" }), stroke: new Stroke({ color: "#000", width: 3 }), offsetY: -10, placement: bad ? "point" : "line" }) })];
  }
  if (f.get("deckvtx")) return [new Style({ image: new CircleStyle({ radius: 3, fill: new Fill({ color: "#fff" }), stroke: new Stroke({ color: "#000", width: 1 }) }), text: new Text({ text: f.get("label") as string, font: "11px sans-serif", fill: new Fill({ color: "#fff" }), stroke: new Stroke({ color: "rgba(0,0,0,0.85)", width: 3 }), offsetY: 12 }), zIndex: 3 })];
  if (f.get("deck")) {
    const lid = f.get("lid") as string;
    const sel = lid === S.selected;
    const g = f.getGeometry() as Polygon;
    return [
      new Style({ stroke: new Stroke({ color: "rgba(0,0,0,0.7)", width: sel ? 6 : 4 }), fill: new Fill({ color: deckHatch() }) }),
      new Style({ stroke: new Stroke({ color: "#e8e0c8", width: sel ? 3 : 2, lineDash: [10, 3] }) }),
      new Style({ geometry: () => g.getInteriorPoint(), text: new Text({ text: `${f.get("name")}\n${f.get("deckinfo")}`, font: "12px sans-serif", fill: new Fill({ color: "#fff" }), stroke: new Stroke({ color: "rgba(0,0,0,0.85)", width: 3 }), overflow: true }) }),
    ];
  }
  if (f.get("spotring")) return [new Style({ stroke: new Stroke({ color: "rgba(123,227,255,0.8)", width: 1.2, lineDash: [4, 4] }) })];
  if (f.get("cell")) {
    const lid = f.get("lid") as string;
    const g = f.getGeometry() as Polygon;
    return [new Style({ geometry: () => g.getInteriorPoint(), text: new Text({ text: f.get("name"), font: "bold 12px sans-serif", fill: new Fill({ color: "#fff" }), stroke: new Stroke({ color: colourOf(lid, 1), width: 3 }), overflow: true }) })];
  }
  if (f.getGeometry() instanceof LineString) return lineStyle(f, res);
  const lid = f.get("lid") as string;
  const sel = lid === S.selected;
  const flashAt = S.flash.get(lid);
  const flashing = flashAt !== undefined && performance.now() - flashAt < 1400;
  const col = colourOf(lid, 1);
  const styles: Style[] = [];
  if (flashing) styles.push(new Style({ stroke: new Stroke({ color: "rgba(255,255,255,0.9)", width: 9 }) }));
  if (sel) styles.push(new Style({ stroke: new Stroke({ color: "rgba(255,255,255,0.85)", width: 6 }), fill: new Fill({ color: colourOf(lid, 0.12) }) }));
  styles.push(new Style({ stroke: new Stroke({ color: col, width: sel ? 3 : 2 }) }));
  const g = f.getGeometry() as Polygon;
  styles.push(
    new Style({
      geometry: () => g.getInteriorPoint(),
      text: new Text({ text: f.get("name"), font: "12px sans-serif", fill: new Fill({ color: "#fff" }), stroke: new Stroke({ color: col, width: 3 }), overflow: true }),
    }),
  );
  return styles;
}

export function controlStyle(f: any): Style[] {
  const spline = f.get("kind") === "spline";
  const locked = f.get("locked");
  return [
    new Style({
      stroke: new Stroke({ color: locked ? "#999" : "#ffeb78", width: 1.5, lineDash: spline ? [6, 5] : undefined }),
      fill: new Fill({ color: "rgba(255,255,255,0.01)" }), // a (nearly) transparent fill so the shape can be dragged by its inside
    }),
    new Style({
      geometry: (ft) => {
        const g = ft.getGeometry() as Polygon;
        const ring = g.getCoordinates()[0];
        return new MultiPoint(ring.slice(0, -1));
      },
      image: new CircleStyle({ radius: 5, fill: new Fill({ color: "#ffeb78" }), stroke: new Stroke({ color: "#000", width: 1.5 }) }),
    }),
    // midpoint handles: click one to insert a vertex there (drag any edge to insert one and move it)
    new Style({
      geometry: () => new MultiPoint(midHandles),
      image: new CircleStyle({ radius: 3.5, fill: new Fill({ color: "rgba(255,235,120,0.25)" }), stroke: new Stroke({ color: "#ffeb78", width: 1.2 }) }),
    }),
  ];
}

export function handleStyle(f: any): Style {
  const role = f.get("role");
  if (role === "node") {
    const on = f.get("nid") === S.selectedNode;
    return new Style({ image: new CircleStyle({ radius: on ? 8 : 6, fill: new Fill({ color: on ? "#fff" : "#ffeb78" }), stroke: new Stroke({ color: "#000", width: 1.5 }) }), zIndex: 3 });
  }
  if (role === "rtop") {
    const on = f.get("nid") === S.selectedNode;
    return new Style({ image: new RegularShape({ points: 4, radius: on ? 11 : 9, fill: new Fill({ color: on ? "#fff" : "#f2e6d0" }), stroke: new Stroke({ color: "#000", width: 1.5 }) }), zIndex: 4 });
  }
  if (role === "ltop") {
    const on = f.get("nid") === S.selectedNode;
    return new Style({ image: new RegularShape({ points: 3, radius: on ? 10 : 8, rotation: Math.PI, fill: new Fill({ color: on ? "#fff" : "#9fd6ff" }), stroke: new Stroke({ color: "#000", width: 1.5 }) }), zIndex: 4 });
  }
  if (role === "dtop") {
    const on = f.get("nid") === S.selectedNode;
    return new Style({ image: new RegularShape({ points: 4, radius: on ? 10 : 8, angle: Math.PI / 4, fill: new Fill({ color: on ? "#fff" : f.get("gen") ? "#c9b46a" : "#ffe27a" }), stroke: new Stroke({ color: "#000", width: 1.5 }) }), zIndex: 4 });
  }
  if (role === "dmid") return new Style({ image: new CircleStyle({ radius: 4, fill: new Fill({ color: "rgba(233,210,138,0.3)" }), stroke: new Stroke({ color: "#e9d28a", width: 1.2 }) }), zIndex: 1 });
  if (role === "lmid") return new Style({ image: new CircleStyle({ radius: 4, fill: new Fill({ color: "rgba(159,214,255,0.3)" }), stroke: new Stroke({ color: "#9fd6ff", width: 1.2 }) }), zIndex: 1 });
  if (role === "rmid") return new Style({ image: new CircleStyle({ radius: 4, fill: new Fill({ color: "rgba(242,230,208,0.3)" }), stroke: new Stroke({ color: "#f2e6d0", width: 1.2 }) }), zIndex: 1 });
  if (role === "rbot") return new Style({ image: new CircleStyle({ radius: 6, fill: new Fill({ color: "rgba(232,216,192,0.35)" }), stroke: new Stroke({ color: "#e8d8c0", width: 2 }) }), zIndex: 3 });
  if (role === "rwidth") return new Style({ image: new RegularShape({ points: 4, radius: 5, angle: Math.PI / 4, fill: new Fill({ color: "#e8d8c0" }), stroke: new Stroke({ color: "#000", width: 1 }) }), zIndex: 3 });
  if (role === "spot") return new Style({ image: new CircleStyle({ radius: 8, fill: new Fill({ color: "rgba(123,227,255,0.3)" }), stroke: new Stroke({ color: "#7be3ff", width: 2 }) }), zIndex: 4 });
  if (role === "vsel") return new Style({ image: new CircleStyle({ radius: 10, fill: new Fill({ color: "rgba(255,80,160,0.25)" }), stroke: new Stroke({ color: "#ff50a0", width: 2.5 }) }), zIndex: 5 });
  if (role === "weld") return new Style({ image: new CircleStyle({ radius: 8, fill: new Fill({ color: "rgba(0,0,0,0)" }), stroke: new Stroke({ color: "#7be3ff", width: 2 }) }), zIndex: 4 });
  if (role === "pvert") return new Style({ image: new CircleStyle({ radius: 5.5, fill: new Fill({ color: "#fff" }), stroke: new Stroke({ color: "#000", width: 1.5 }) }), zIndex: 3 });
  if (role === "pmid") return new Style({ image: new CircleStyle({ radius: 4, fill: new Fill({ color: "rgba(255,255,255,0.3)" }), stroke: new Stroke({ color: "#fff", width: 1.2 }) }), zIndex: 1 });
  if (role === "mid") return new Style({ image: new CircleStyle({ radius: 4, fill: new Fill({ color: "rgba(255,235,120,0.25)" }), stroke: new Stroke({ color: "#ffeb78", width: 1.2 }) }), zIndex: 1 });
  if (role === "radius") return new Style({ image: new RegularShape({ points: 4, radius: 8, angle: Math.PI / 4, fill: new Fill({ color: "#ff9a1f" }), stroke: new Stroke({ color: "#000", width: 1.5 }) }), zIndex: 2 });
  return new Style({ image: new RegularShape({ points: 4, radius: 9, fill: new Fill({ color: "#ffeb78" }), stroke: new Stroke({ color: "#000", width: 1.5 }) }), zIndex: 2 }); // hill centre: a diamond
}

export function edgeLabelStyle(f: any): Style {
  const sel = S.selectedEdges.includes(f.get("edge"));
  return new Style({
    text: new Text({
      text: `e${f.get("edge")}`,
      font: sel ? "bold 13px sans-serif" : "11px sans-serif",
      fill: new Fill({ color: sel ? "#fff" : "#e8e8e8" }),
      stroke: new Stroke({ color: sel ? "#d9480f" : "rgba(0,0,0,0.85)", width: 3 }),
      overflow: true,
      offsetY: -12,
    }),
  });
}

export const warnStyle = new Style({
  image: new RegularShape({ points: 3, radius: 9, fill: new Fill({ color: "rgba(255,150,0,0.92)" }), stroke: new Stroke({ color: "#000", width: 1.5 }) }),
});


