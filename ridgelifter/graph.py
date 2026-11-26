"""Node-and-link graphs on a layer dict (v6.2 R3): the part that network, ridge, line and dunes layers share.

A layer with a graph has `nodes` (a list of dicts with an `id`, `x` and `y`) and `links` (a list of `[from_id, to_id]` pairs). Rivers and canyons are directed (the link order is the flow);
ridges, lines and dune crests are not. Everything here is a plain function on that dict; it knows nothing about heights, widths or shapes, so each layer type keeps its own node fields and
only the bookkeeping is shared. Imports only `kernel`.
"""

from __future__ import annotations

from ridgelifter.kernel import ModelError


def node_ids(layer: dict) -> list[str]:
    return [n["id"] for n in layer["nodes"]]


def find_node(layer: dict, ref: str) -> dict:
    """The node with this id, or a ModelError that lists the ids there are."""
    for n in layer["nodes"]:
        if n["id"] == ref:
            return n
    raise ModelError(f"no node {ref!r} in {layer['name']!r}; nodes: {node_ids(layer)}")


def next_id(layer_or_nodes, prefix: str = "n", reuse_gaps: bool = False) -> str:
    """A new node id: `prefix` + a number. reuse_gaps=True takes the lowest unused number (networks); False takes one more than the highest (ridges, lines, dune crests)."""
    nodes = layer_or_nodes["nodes"] if isinstance(layer_or_nodes, dict) else layer_or_nodes
    nums = [int(n["id"][len(prefix):]) for n in nodes if str(n.get("id", "")).startswith(prefix) and n["id"][len(prefix):].isdigit()]
    if reuse_gaps:
        used = set(nums)
        i = 1
        while i in used:
            i += 1
        return f"{prefix}{i}"
    return f"{prefix}{max(nums or [0]) + 1}"


def find_link(layer: dict, a: str, b: str, directed: bool = False) -> list[str] | None:
    """The stored link between a and b (a -> b only when directed), or None."""
    for lk in layer["links"]:
        if (lk[0] == a and lk[1] == b) or (not directed and lk[0] == b and lk[1] == a):
            return lk
    return None


def midpoint(a: dict, b: dict) -> tuple[float, float]:
    return (a["x"] + b["x"]) / 2.0, (a["y"] + b["y"]) / 2.0


def adjacency(layer: dict) -> dict[str, list[str]]:
    """Undirected neighbours of every node, in link order. Links to missing nodes are ignored."""
    adj: dict[str, list[str]] = {n["id"]: [] for n in layer["nodes"]}
    for a, b in layer["links"]:
        if a in adj and b in adj:
            adj[a].append(b)
            adj[b].append(a)
    return adj


def degrees(layer: dict) -> dict[str, int]:
    return {k: len(v) for k, v in adjacency(layer).items()}


def components(layer: dict) -> dict[str, int]:
    """Connected component number of every node (numbered in node order)."""
    adj = adjacency(layer)
    comp: dict[str, int] = {}
    n_comp = 0
    for n in adj:
        if n in comp:
            continue
        stack = [n]
        while stack:
            u = stack.pop()
            if u in comp:
                continue
            comp[u] = n_comp
            stack.extend(adj[u])
        n_comp += 1
    return comp


def chains(layer: dict) -> list[list[str]]:
    """The runs of node ids between forks and ends (undirected). A lone loop of degree-2 nodes comes out as one closed chain."""
    adj: dict[str, list[str]] = {n["id"]: [] for n in layer["nodes"]}
    for a, b in layer["links"]:
        adj[a].append(b)
        adj[b].append(a)
    seen: set[frozenset] = set()
    out: list[list[str]] = []

    def walk(start: str, nxt: str) -> list[str]:
        run = [start, nxt]
        seen.add(frozenset((start, nxt)))
        while len(adj[run[-1]]) == 2:
            a, b = adj[run[-1]]
            n2 = b if a == run[-2] else a
            if frozenset((run[-1], n2)) in seen:
                break
            seen.add(frozenset((run[-1], n2)))
            run.append(n2)
        return run

    for nid, nb in adj.items():
        if len(nb) != 2:
            for n2 in nb:
                if frozenset((nid, n2)) not in seen:
                    out.append(walk(nid, n2))
    for nid, nb in adj.items():  # whatever is left is a loop
        for n2 in nb:
            if frozenset((nid, n2)) not in seen:
                out.append(walk(nid, n2))
    return out


def neighbours(layer: dict, node: str) -> list[str]:
    """The ids at the other end of every link of this node, in link order."""
    return [b if a == node else a for a, b in layer["links"] if node in (a, b)]


def remove_node(layer: dict, node: str, directed: bool = False, bridge: bool = True) -> list[str]:
    """Delete a node and its links. A node that passes through is bridged, like deleting a vertex: with directed=True that is one incoming and one outgoing link (the bridge keeps their
    direction); undirected, exactly two links (the neighbours are joined in link order). bridge=False only deletes the node and its links. Returns the node's former neighbours."""
    nb = neighbours(layer, node)
    join = None
    if bridge and directed:
        ins = [lk for lk in layer["links"] if lk[1] == node]
        outs = [lk for lk in layer["links"] if lk[0] == node]
        join = [ins[0][0], outs[0][1]] if len(ins) == 1 and len(outs) == 1 else None
    elif bridge:
        join = [nb[0], nb[1]] if len(nb) == 2 else None
    layer["links"] = [lk for lk in layer["links"] if node not in lk]
    if join is not None:
        layer["links"].append(join)
    layer["nodes"] = [n for n in layer["nodes"] if n["id"] != node]
    return nb


def split_link(layer: dict, link: list[str], node: dict) -> None:
    """Put `node` (already built, with its id) on `link`: the link becomes two, in the same place in the list."""
    layer["nodes"].append(node)
    i = layer["links"].index(link)
    layer["links"][i:i + 1] = [[link[0], node["id"]], [node["id"], link[1]]]


def connect(layer: dict, a: str, b: str) -> bool:
    """Link two different existing nodes (undirected: nothing happens when they are already linked). Returns whether a link was added."""
    find_node(layer, a)
    find_node(layer, b)
    if a == b:
        raise ModelError("a link needs two different nodes")
    if find_link(layer, a, b) is not None:
        return False
    layer["links"].append([a, b])
    return True


def disconnect(layer: dict, a: str, b: str) -> list[str]:
    """Remove the link between a and b (either direction); the nodes stay. Returns the link removed."""
    find_node(layer, a)
    find_node(layer, b)
    have = find_link(layer, a, b)
    if have is None:
        raise ModelError(f"no link {a!r} - {b!r}")
    layer["links"].remove(have)
    return have
