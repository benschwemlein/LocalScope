"""
Graph lookups the search agent can call instead of grepping for connections.

The agent finds how files connect one grep at a time: read a class, grep for
its name, read the callers. This module answers the same questions from a
graph built once at index time, so the agent can ask directly:

    callers(path)          files whose methods call methods in path, files
                           that construct it, and client files whose HTTP
                           calls reach its routes. Calls made through an
                           interface or superclass of path are included,
                           because with dependency injection a caller
                           usually holds the interface, not the class.
    dependencies(path)     the reverse: what path calls, constructs, extends
                           or reaches over HTTP.
    implementations(path)  classes that extend or implement path.

Sources, all built without a model: the per-file graph (graph_builder:
IMPORTS / INVOKES / INHERITS / REFERENCES), the cross-language REST edges
(rest_edges), and the Java method call graph (method_graph), aggregated to
files here. The method graph resolves a call through the receiver's declared
type, which is what makes constructor-injected Spring fields visible.
"""

import json
import os
import time
from collections import defaultdict

from graph.edge import EdgeType
from graph.graph_builder import build_incremental
from graph.graph_store import GraphStore
from graph.method_graph import extract_method_graph

MAX_RESULTS = 30

GRAPH_TOOLS = [
    {"type": "function", "function": {
        "name": "callers",
        "description": "List the files that use a file: files whose methods call its methods "
                       "(including calls through an interface or superclass it implements), "
                       "files that construct it, and frontend files whose HTTP calls reach its "
                       "endpoints. Looked up from a prebuilt code graph, much faster than grep.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "File path relative to the repository root"},
        }, "required": ["path"]},
    }},
    {"type": "function", "function": {
        "name": "dependencies",
        "description": "List the files a file uses: whose methods it calls, what it constructs, "
                       "extends or implements, and the backend endpoints its HTTP calls reach. "
                       "Looked up from a prebuilt code graph.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "File path relative to the repository root"},
        }, "required": ["path"]},
    }},
    {"type": "function", "function": {
        "name": "implementations",
        "description": "List the classes that extend or implement a class or interface. "
                       "Looked up from a prebuilt code graph.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "File path relative to the repository root"},
        }, "required": ["path"]},
    }},
]


def _is_test(path: str) -> bool:
    p = path.replace(os.sep, "/").lower()
    return "/src/test/" in p or "/test/" in p or p.endswith((".spec.ts", "test.java", "tests.java"))


class CodeGraph:
    """File-level view over the file graph plus the aggregated method calls."""

    def __init__(self, store: GraphStore, method_calls: list[tuple[str, str]]):
        self.store = store
        g = store._g
        # file -> {other file: set of reasons}
        self._in: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        self._out: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        self._parents: dict[str, set[str]] = defaultdict(set)    # class -> supertypes
        self._children: dict[str, set[str]] = defaultdict(set)   # type -> implementors

        for u, v, data in g.edges(data=True):
            kind = data.get("edge_type")
            if kind == EdgeType.INHERITS.value:
                self._parents[u].add(v)
                self._children[v].add(u)
            elif kind == EdgeType.INVOKES.value:
                self._link(u, v, "constructs")
            elif kind == EdgeType.CALLS_ENDPOINT.value:
                self._link(u, v, "HTTP call")

        for caller, callee in method_calls:
            cf, cm = caller.split("::", 1)
            tf, tm = callee.split("::", 1)
            if cf != tf:
                self._link(cf, tf, f"calls {tm}()")

    def _link(self, src: str, dst: str, why: str) -> None:
        self._out[src][dst].add(why)
        self._in[dst][src].add(why)

    @staticmethod
    def _supertypes(children_to_parents: dict[str, set[str]], path: str) -> list[str]:
        seen, todo = [], [path]
        while todo:
            p = todo.pop()
            for parent in children_to_parents.get(p, ()):
                if parent not in seen and parent != path:
                    seen.append(parent)
                    todo.append(parent)
        return seen

    def callers(self, path: str) -> dict[str, set[str]]:
        found: dict[str, set[str]] = defaultdict(set)
        for f, why in self._in.get(path, {}).items():
            found[f] |= why
        for sup in self._supertypes(self._parents, path):
            name = os.path.splitext(os.path.basename(sup))[0]
            for f, why in self._in.get(sup, {}).items():
                if f != path:
                    found[f] |= {f"{w} via {name}" for w in why}
        return found

    def dependencies(self, path: str) -> dict[str, set[str]]:
        found: dict[str, set[str]] = defaultdict(set)
        for f, why in self._out.get(path, {}).items():
            found[f] |= why
        for sup in self._parents.get(path, ()):
            found[sup].add("extends or implements")
        return found

    def implementations(self, path: str) -> list[str]:
        return self._supertypes(self._children, path)

    def footer(self, path: str, per_kind: int = 8) -> str:
        """Short neighbour list appended to the agent's first read of a file."""
        def top(found) -> tuple[list[str], int]:
            if isinstance(found, list):
                return [f for f in found if not _is_test(f)][:per_kind], len(found)
            ranked = sorted(found.items(), key=lambda kv: (_is_test(kv[0]), -len(kv[1]), kv[0]))
            return [f for f, _ in ranked if not _is_test(f)][:per_kind], len(found)

        lines = []
        for label, found in (("Called by", self.callers(path)),
                             ("Uses", self.dependencies(path)),
                             ("Implemented by", self.implementations(path))):
            shown, total = top(found)
            if shown:
                more = f" (+{total - len(shown)} more)" if total > len(shown) else ""
                lines.append(f"{label}: " + ", ".join(shown) + more)
        return ("[code graph for this file]\n" + "\n".join(lines)) if lines else ""

    @staticmethod
    def format(path: str, kind: str, found) -> str:
        if not found:
            return f"no {kind} found in the graph for {path}"
        if isinstance(found, list):
            lines = found[:MAX_RESULTS]
        else:
            # Production code first, then by how many connections, so test
            # classes (which call everything) do not crowd out real callers.
            ranked = sorted(found.items(), key=lambda kv: (_is_test(kv[0]), -len(kv[1]), kv[0]))[:MAX_RESULTS]
            lines = [f"{f}  ({', '.join(sorted(why)[:4])}{', ...' if len(why) > 4 else ''})"
                     for f, why in ranked]
        more = f"\n({len(found) - MAX_RESULTS} more not shown)" if len(found) > MAX_RESULTS else ""
        return f"{kind} of {path}:\n" + "\n".join(lines) + more


def build_code_graph(repo_root: str, out_dir: str, log_fn=print) -> tuple[CodeGraph, dict]:
    """Build (or load) the graph for repo_root under out_dir. Returns the graph
    and timings. The file graph is incremental; the method calls are cached."""
    os.makedirs(out_dir, exist_ok=True)
    stats = {}
    t = time.monotonic()
    store = build_incremental(repo_root, os.path.join(out_dir, "file_graph.json"),
                              log_fn=lambda m: None)
    stats["file_graph_s"] = round(time.monotonic() - t, 1)

    calls_path = os.path.join(out_dir, "method_calls.json")
    if os.path.exists(calls_path):
        with open(calls_path, encoding="utf-8") as fh:
            cached = json.load(fh)
        calls, stats["method_graph_s"] = [tuple(c) for c in cached["calls"]], cached["seconds"]
        stats["resolution"] = cached["resolution"]
    else:
        t = time.monotonic()
        _methods, calls, rate = extract_method_graph(repo_root, log_fn=log_fn)
        secs = round(time.monotonic() - t, 1)
        with open(calls_path, "w", encoding="utf-8") as fh:
            json.dump({"calls": calls, "seconds": secs, "resolution": rate}, fh)
        stats["method_graph_s"], stats["resolution"] = secs, rate

    graph = CodeGraph(store, calls)
    stats["nodes"], stats["edges"], stats["method_calls"] = store.node_count, store.edge_count, len(calls)
    log_fn(f"[code_graph] {stats}")
    return graph, stats
