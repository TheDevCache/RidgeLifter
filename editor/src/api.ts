import type { ToolArgs, ToolName } from "./api_tools";
import type { ActivityLine } from "./types";
import { reportError } from "./errorbox";

export class ApiError extends Error {
  kind?: string;
  constructor(message: string, kind?: string) {
    super(message);
    this.kind = kind;
  }
}

/** Run one engine tool. Every edit the editor makes is one of these calls: the same code path the MCP server uses. */
export async function call<T = any, K extends ToolName = ToolName>(tool: K, args: ToolArgs[K] = {} as ToolArgs[K], who = "user", signal?: AbortSignal): Promise<T> {
  const r = await fetch(`/api/tool/${tool}`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ args, who }), signal });
  let data: any;
  try {
    data = await r.json();
  } catch {
    throw new ApiError(`engine returned ${r.status}`);
  }
  if (!r.ok) {
    if (data?.kind === "internal") reportError({ message: data.error ?? r.statusText, trace: data.trace, log: data.log, tool, argKeys: Object.keys(args ?? {}), where: "engine" }); // v8 E7
    throw new ApiError(data?.error ?? r.statusText, data?.kind);
  }
  return data as T;
}

/** POST a JSON body to a plain engine route (the editor-only ones, such as the file dialog). */
export async function postJSON<T = any>(path: string, body: unknown): Promise<T> {
  const r = await fetch(path, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new ApiError((data as any)?.error ?? r.statusText);
  return data as T;
}

/** The system file dialog (on Windows the standard Open / Save / folder dialogs), shown by the engine. Returns the chosen path, or null if cancelled. */
export async function pickPath(mode: "open" | "save" | "folder", kind: "project" | "mesh" | "any", title: string, name = ""): Promise<string | null> {
  return (await postJSON<{ path: string | null }>("/api/pick", { mode, kind, title, name })).path;
}

export async function getJSON<T = any>(path: string, signal?: AbortSignal): Promise<T> {
  const r = await fetch(path, { signal });
  const data = await r.json();
  if (!r.ok) throw new ApiError(data?.error ?? r.statusText);
  return data as T;
}

export interface EngineEvent {
  type: "hello" | "edit" | "status" | "project" | "variants" | "proposal";
  version?: number;
  entry?: { id: string; who: string; reason: string | null; summary: string; layers: string[]; undoes: string | null; time: number; tool: string };
  who?: string;
  text?: string;
  time?: number;
  [k: string]: unknown;
}

/** The live feed: edits from every client (the user's own, the agent's) arrive here the moment they happen. */
export function connectEvents(onEvent: (e: EngineEvent) => void, onState: (up: boolean) => void): void {
  let delay = 500;
  const open = () => {
    const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
    ws.onopen = () => {
      delay = 500;
      onState(true);
    };
    ws.onmessage = (m) => {
      try {
        onEvent(JSON.parse(m.data));
      } catch {
        /* ignore malformed */
      }
    };
    ws.onclose = () => {
      onState(false);
      setTimeout(open, delay);
      delay = Math.min(delay * 2, 8000);
    };
  };
  open();
}

export function lineOf(e: EngineEvent): ActivityLine | null {
  if (e.type === "edit" && e.entry) {
    return { kind: "edit", time: e.entry.time, who: e.entry.who, text: e.entry.summary, reason: e.entry.reason, layers: e.entry.layers, id: e.entry.id };
  }
  if (e.type === "status") return { kind: "status", time: e.time ?? Date.now() / 1000, who: e.who ?? "agent", text: String(e.text ?? "") };
  if (e.type === "project") return { kind: "project", time: Date.now() / 1000, who: "engine", text: "project replaced (opened or new)" };
  return null;
}
