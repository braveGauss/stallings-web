"""
Stallings Folding Algorithm with Step-by-Step Graph Visualization

Conventions:
- Free group generators: given as single lowercase letters, e.g. ["a", "b", "c"].
- Their inverses are uppercase: "A", "B", "C".
- Subgroup generators: words in these letters (e.g. "abA", "bcaC").

Output:
- PNG images for each stage of folding: "fold_stage_0.png", "fold_stage_1.png", ...
- Each generator has its own color; inverses use the same color.
- The graph is directed; base vertex v is drawn black, others white.

Author: (adapted for your project)
"""

import itertools
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
from collections import deque


# ---------- Basic Utilities ----------
def print_color_legend(color_map):
    print("Edge color legend:")
    for gen, col in color_map.items():
        print(f"  color {col} stands for generator {gen}")

def reduce_word(word: str) -> str:
    """
    Return the freely reduced form of a word in generators a,b,c,... and inverses A,B,C,...
    """
    stack = []
    for ch in word:
        if not stack:
            stack.append(ch)
        else:
            # cancellation rule: x followed by X (inverse)
            if stack[-1] == inverse_letter(ch):
                stack.pop()
            else:
                stack.append(ch)
    return "".join(stack)

def inverse_letter(ch: str) -> str:
    """Return the inverse of a generator letter."""
    if len(ch) != 1:
        raise ValueError("Letters must be single characters.")
    return ch.upper() if ch.islower() else ch.lower()


# ---------- Disjoint Set (Union-Find) for Vertex Identification ----------

class UnionFind:
    def __init__(self):
        self.parent = {}

    def make(self, x):
        if x not in self.parent:
            self.parent[x] = x

    def find(self, x):
        # Path compression
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            self.parent[ry] = rx


# ---------- Graph Data Structures ----------

class Edge:
    def __init__(self, eid, u, v, label):
        self.id = eid
        self.u = u  # tail (source)
        self.v = v  # head (target)
        self.label = label  # generator or its inverse

    def __repr__(self):
        return f"Edge({self.id}, {self.u}->{self.v}, {self.label})"


class StallingsGraph:
    def __init__(self, free_generators):
        """
        free_generators: list of generator names, e.g. ["a","b","c"].
        """
        self.free_generators = free_generators
        self.uf = UnionFind()
        self.next_vertex_id = 0
        self.next_edge_id = 0
        self.edges = []  # list of Edge
        self.vertices = set()

        # Create base vertex 0
        self.base = self.new_vertex()

    def new_vertex(self):
        v = self.next_vertex_id
        self.next_vertex_id += 1
        self.uf.make(v)
        self.vertices.add(v)
        return v

    def add_directed_edge(self, u, v, label):
        e = Edge(self.next_edge_id, u, v, label)
        self.next_edge_id += 1
        self.edges.append(e)

    def compress_vertices(self):
        """
        Apply union-find representatives to all vertices and edges.
        Remove isolated vertex representatives from self.vertices.
        """
        # Update vertices
        new_vertices = set(self.uf.find(v) for v in self.vertices)
        self.vertices = new_vertices

        # Update edges
        for e in self.edges:
            e.u = self.uf.find(e.u)
            e.v = self.uf.find(e.v)

    def remove_duplicate_edges(self):
        """
        Remove duplicate edges with same (u, v, label).
        Keep only one instance of each.
        """
        seen = {}
        new_edges = []
        for e in self.edges:
            key = (e.u, e.v, e.label)
            if key not in seen:
                seen[key] = e
                new_edges.append(e)
        self.edges = new_edges

    # ------------------------------------------------------------------
    # Maximal tree and paths from the base
    # ------------------------------------------------------------------

    def _build_undirected_adj(self):
        """
        Build an undirected adjacency list.

        For each edge e: u --(label)--> v, we add:
            u -> (v, e, +1)   (forward direction)
            v -> (u, e, -1)   (backward direction)
        """
        self.compress_vertices()
        adj = {v: [] for v in self.vertices}
        for e in self.edges:
            adj[e.u].append((e.v, e, +1))
            adj[e.v].append((e.u, e, -1))
        return adj

    def _spanning_tree_from_base(self):
        """
        BFS spanning tree of the underlying undirected graph starting at the base.

        Returns:
            parent: dict vertex -> parent vertex (base has parent None)
            parent_step: dict vertex -> (edge, direction) used to reach it
                          direction = +1 if parent --e--> child,
                                      -1 if parent <--e-- child
            tree_edges: set of edge.id used in the tree
        """
        adj = self._build_undirected_adj()
        base = self.uf.find(self.base)

        parent = {base: None}
        parent_step = {base: None}
        tree_edges = set()

        Q = deque([base])
        while Q:
            v = Q.popleft()
            for (nbr, edge, direction) in adj.get(v, []):
                if nbr not in parent:
                    parent[nbr] = v
                    parent_step[nbr] = (edge, direction)
                    tree_edges.add(edge.id)
                    Q.append(nbr)

        return parent, parent_step, tree_edges

    def _word_base_to(self, target, parent, parent_step):
        """
        Reconstruct the word in generators along the unique path
        in the spanning tree from base to 'target'.
        """
        base = self.uf.find(self.base)
        if target == base:
            return ""

        steps = []
        v = target
        while parent[v] is not None:
            edge, direction = parent_step[v]
            steps.append((edge, direction))
            v = parent[v]

        # steps currently describe path from target back to base; reverse
        steps.reverse()

        letters = []
        for edge, direction in steps:
            if direction == +1:
                # parent --edge--> child
                letters.append(edge.label)
            else:
                # parent <--edge-- child : we traverse edge backwards
                letters.append(edge.label.upper())
        return "".join(letters)

    def _inverse_word(self, w: str) -> str:
        """Return the inverse word (reverse order, invert each letter)."""
        return "".join(inverse_letter(ch) for ch in reversed(w))

    # ------------------------------------------------------------------
    # Helper: basis from a spanning tree + edge ↦ basis generator index
    # ------------------------------------------------------------------
    def _compute_basis_from_tree(self):
        """
        Build a free basis for the subgroup from a spanning tree, and
        record which non-tree edge corresponds to which basis generator.

        Returns:
            parent, parent_step, tree_edges, basis_words, edge_to_gen_idx

        - parent, parent_step, tree_edges: as in _spanning_tree_from_base
        - basis_words: list of freely reduced loop words (strings) that
                       form a free basis (what final_subgroup_generators
                       should return).
        - edge_to_gen_idx: dict mapping edge.id -> index in basis_words
                           (0-based). If an edge is in the tree, it will
                           not appear in this map.
        """
        parent, parent_step, tree_edges = self._spanning_tree_from_base()

        basis_words = []
        edge_to_gen_idx = {}
        seen = {}  # map loop_word_red -> idx to avoid duplicates

        for e in self.edges:
            # Only consider edges in the component of the base
            if e.u not in parent or e.v not in parent:
                continue
            # Ignore tree edges
            if e.id in tree_edges:
                continue

            # path from base to u in the tree
            w_u = self._word_base_to(e.u, parent, parent_step)
            # edge e itself (u -> v) with label e.label
            middle = e.label
            # path from v back to base = inverse of path base -> v
            w_v = self._word_base_to(e.v, parent, parent_step)
            w_v_inv = self._inverse_word(w_v)

            # Loop word: base -> u, then e, then v -> base
            loop_word = w_u + middle + w_v_inv
            loop_word_red = reduce_word(loop_word)

            if not loop_word_red:
                continue

            if loop_word_red in seen:
                idx = seen[loop_word_red]
            else:
                idx = len(basis_words)
                basis_words.append(loop_word_red)
                seen[loop_word_red] = idx

            edge_to_gen_idx[e.id] = idx

        return parent, parent_step, tree_edges, basis_words, edge_to_gen_idx



    # ---------- Initial Construction from Subgroup Generators ----------

    def add_subgroup_generators(self, subgroup_generators):
        """
        Build initial graph from freely reduced subgroup generators.
        Each reduced word becomes a loop at the base vertex.

        Convention:
        - Free generators: given as lowercase (e.g. "a", "b").
        - Inverses: uppercase (e.g. "A", "B").
        - We store labels as lowercase generator names.
        - Direction:
            * lowercase 'a' : edge current -> new_v with label 'a'
            * uppercase 'A' : edge new_v -> current with label 'a'
        """
        allowed = {g.lower() for g in self.free_generators}

        for w in subgroup_generators:
            # 1. Freely reduce the word
            w_red = reduce_word(w)

            # If fully reduced to empty: trivial loop, nothing to add
            if w_red == "":
                continue

            # 2. Build the geometric path for the reduced word
            current = self.base
            for ch in w_red:
                gen = ch.lower()
                if gen not in allowed:
                    raise ValueError(f"Letter '{ch}' not a generator or its inverse.")

                new_v = self.new_vertex()

                if ch.islower():
                    # forward direction: current -> new_v
                    self.add_directed_edge(current, new_v, gen)
                else:
                    # uppercase: reverse direction: new_v -> current
                    self.add_directed_edge(new_v, current, gen)

                # advance current vertex along the word
                current = new_v

            # 3. Close the loop by identifying end with base vertex
            self.uf.union(self.base, current)
            self.compress_vertices()

        # Cleanup once at the end
        self.compress_vertices()
        self.remove_duplicate_edges()


    # ---------- Folding Algorithm ----------

    def find_fold_pair(self):
        """
        Find a pair of edges that can be folded.

        Logic (mirrors my_answers.py / nonred_edges):
        - First look for two edges with the same tail (incident vertex) and same label.
        - If none, look for two edges with the same head (terminal vertex) and same label.
        - Return (mode, e1, e2), where:
            mode == "out"  -> same tail, fold their heads together
            mode == "in"   -> same head, fold their tails together
        - If no fold is possible, return (None, None, None).
        """
        # Make sure vertices/edges use current union-find reps
        self.compress_vertices()

        # --------- 1) Same tail (incident vertex) + same label  ----------
        # This corresponds to same_incident_pairs in my_answers.txt
        outgoing = {}
        for e in self.edges:
            # key by (tail, label); we keep case so "a" and "A" are distinct labels
            key = (e.u, e.label)
            if key not in outgoing:
                outgoing[key] = []
            outgoing[key].append(e)

        for key, edgelist in outgoing.items():
            if len(edgelist) >= 2:
                # found two edges: e1: v -> w1, e2: v -> w2 with same label
                return "out", edgelist[0], edgelist[1]

        # --------- 2) Same head (terminal vertex) + same label  ----------
        # This corresponds to same_terminal_pairs in my_answers.txt
        incoming = {}
        for e in self.edges:
            key = (e.v, e.label)
            if key not in incoming:
                incoming[key] = []
            incoming[key].append(e)

        for key, edgelist in incoming.items():
            if len(edgelist) >= 2:
                # found two edges: e1: w1 -> v, e2: w2 -> v with same label
                return "in", edgelist[0], edgelist[1]

        # No reducible pair left
        return None, None, None


    def fold_once(self):
        """
        Perform a single Stallings fold step if possible.

        If mode == "out":
            we have e1: v -> w1, e2: v -> w2 (same label, same tail),
            so we identify w1 and w2.

        If mode == "in":
            we have e1: w1 -> v, e2: w2 -> v (same label, same head),
            so we identify w1 and w2 (the tails).

        Returns True if a fold was performed, False if the graph is already folded.
        """
        mode, e1, e2 = self.find_fold_pair()
        if mode is None:
            return False  # no folds left

        if mode == "out":
            # Same tail v, same label; fold the heads together
            w1, w2 = e1.v, e2.v
            self.uf.union(w1, w2)
        elif mode == "in":
            # Same head v, same label; fold the tails together
            w1, w2 = e1.u, e2.u
            self.uf.union(w1, w2)
        else:
            # Should never happen, but be safe
            return False

        # Apply identifications
        self.compress_vertices()

        # Remove duplicate edges after identification
        self.remove_duplicate_edges()

        return True


    def fully_fold(self, draw_callback=None):
        """
        Repeatedly apply fold_once until the graph is folded (immersion).
        If draw_callback is provided, call it after each fold step.
        """
        stage = 0
        if draw_callback is not None:
            draw_callback(self, stage)
        while self.fold_once():
            stage += 1

            if draw_callback is not None:
                draw_callback(self, stage)

    # ---------- Visualization ----------

    def to_networkx(self):
        """
        Convert to a NetworkX DiGraph using representative vertices.
        """
        self.compress_vertices()
        G = nx.DiGraph()
        for v in self.vertices:
            G.add_node(v)
        for e in self.edges:
            G.add_edge(e.u, e.v, label=e.label)
        return G


    # ---------- Helper: degrees in the underlying undirected graph ----------

    def _vertex_degrees(self):
        """
        Compute valence of each vertex in the underlying undirected graph.
        Loops contribute 2 to the degree of their vertex (as in your old code).
        Returns: dict {vertex: degree}.
        """
        # Make sure vertices/edges use up-to-date UF representatives
        self.compress_vertices()

        deg = {v: 0 for v in self.vertices}
        for e in self.edges:
            if e.u == e.v:
                # loop counts twice
                deg[e.u] += 2
            else:
                deg[e.u] += 1
                deg[e.v] += 1
        return deg

    # ---------- (1) Membership: g ∈ H? ----------

    def contains_element(
        self,
        word,
        return_path=False,
        return_decomposition=False,
    ):
        """
        Check if a word in the free group (on self.free_generators) lies
        in the subgroup represented by this Stallings graph.

        Parameters
        ----------
        word : str
            Word in letters like 'a','b','c','A','B','C', ...
            - Lowercase = generator.
            - Uppercase = inverse.

        return_path : bool
            If True, also returns the vertex path followed in the graph.

        return_decomposition : bool
            If True and the element lies in H, also returns a decomposition
            of this element in terms of the free basis produced by
            final_subgroup_generators().

            The decomposition is returned as a list of words:
                [ w_1, w_2, ..., w_k ]
            where each w_j is either a basis word or the inverse of a basis
            word (all written as words in the original free generators).

        Returns
        -------
        If return_decomposition is False:
            - bool
              or
            - (bool, path)            if return_path=True

        If return_decomposition is True:
            - (bool, basis_words, decomp_words)
              or
            - (bool, path, basis_words, decomp_words) if return_path=True

          Here:
            * basis_words is the list returned by final_subgroup_generators()
            * decomp_words is:
                  - None if the element is not in H
                  - otherwise a list [w_1, ..., w_k] where each w_j is either
                    some basis_words[i] or its inverse.
        """
        # Freely reduce first
        w_red = reduce_word(word)
        allowed = {g.lower() for g in self.free_generators}

        # Work with UF representative of base
        self.compress_vertices()
        base = self.uf.find(self.base)

        # ------------------------------------------------------------
        # Fast path: only membership / path (old behaviour preserved)
        # ------------------------------------------------------------
        if not return_decomposition:
            current = base
            path = [current]

            for ch in w_red:
                gen = ch.lower()
                if gen not in allowed:
                    raise ValueError(f"Letter '{ch}' is not a generator or its inverse.")

                next_v = None

                if ch.islower():
                    # move along edge current -> v with label gen
                    for e in self.edges:
                        if e.u == current and e.label == gen:
                            next_v = e.v
                            break
                else:
                    # uppercase: move along edge v -> current with label gen
                    for e in self.edges:
                        if e.v == current and e.label == gen:
                            next_v = e.u
                            break

                if next_v is None:
                    if return_path:
                        return False, path
                    return False

                current = next_v
                path.append(current)

            is_member = (current == base)
            if return_path:
                return is_member, path
            return is_member

        # ------------------------------------------------------------
        # Extended mode: membership + decomposition in subgroup basis
        # ------------------------------------------------------------
        # Build basis and identify which edges are basis generators
        parent, parent_step, tree_edges, basis_words, edge_to_gen_idx = \
            self._compute_basis_from_tree()

        current = base
        path = [current]

        # Decomposition as word in basis generators *before* free reduction:
        # store as list of (idx, eps) where eps ∈ {+1, -1}
        decomp = []

        for ch in w_red:
            gen = ch.lower()
            if gen not in allowed:
                raise ValueError(f"Letter '{ch}' is not a generator or its inverse.")

            next_v = None
            edge_used = None
            eps = None  # orientation of basis generator

            if ch.islower():
                # move along edge current -> v with label gen (forward)
                for e in self.edges:
                    if e.u == current and e.label == gen:
                        next_v = e.v
                        edge_used = e
                        eps = +1
                        break
            else:
                # uppercase: move along edge v -> current with label gen (backwards)
                for e in self.edges:
                    if e.v == current and e.label == gen:
                        next_v = e.u
                        edge_used = e
                        eps = -1
                        break

            if next_v is None or edge_used is None:
                # No matching edge: word not in subgroup
                if return_path:
                    return False, path, basis_words, None
                return False, basis_words, None

            # If this edge is a basis edge (non-tree), record generator usage
            if edge_used.id in edge_to_gen_idx:
                idx = edge_to_gen_idx[edge_used.id]
                decomp.append((idx, eps))

            current = next_v
            path.append(current)

        is_member = (current == base)

        if not is_member:
            # Not a closed loop, so not in the subgroup
            if return_path:
                return False, path, basis_words, None
            return False, basis_words, None

        # ------------------------------------------------------------
        # Free reduction in the basis: cancel successive g_i g_i^{-1}
        # ------------------------------------------------------------
        reduced_idx_eps = []
        for idx, eps in decomp:
            if reduced_idx_eps and reduced_idx_eps[-1][0] == idx and reduced_idx_eps[-1][1] == -eps:
                # cancel inverse pair
                reduced_idx_eps.pop()
            else:
                reduced_idx_eps.append((idx, eps))

        # ------------------------------------------------------------
        # Turn (idx, eps) into actual words: basis word or its inverse
        # ------------------------------------------------------------
        decomp_words = []
        for idx, eps in reduced_idx_eps:
            w = basis_words[idx]
            if eps == +1:
                decomp_words.append(w)
            else:
                # inverse of the basis word
                decomp_words.append(self._inverse_word(w))

        if return_path:
            return True, path, basis_words, decomp_words
        return True, basis_words, decomp_words


    # ---------- (2) Rank of the subgroup ----------

    def subgroup_rank(self):
        """
        Compute rank of the subgroup represented by this finite, folded core graph.

        Rank(H) = 1 + E - V, where
        - V = number of vertices,
        - E = number of undirected edges.

        Here E = (sum of vertex degrees) / 2, with loops counted twice.
        """
        deg = self._vertex_degrees()
        V = len(deg)
        # underlying undirected edges
        E = sum(deg.values()) // 2
        return 1 + E - V

    # ---------- (3) Index of H in F_n ----------

    def subgroup_index(self):
        """
        Compute [F_n : H], where F_n is the free group on self.free_generators.

        If the Stallings graph is a finite-sheeted covering of the rose with n petals
        (i.e. all vertices have degree 2n), then the index is the number of vertices.
        Otherwise, the index is infinite.

        Returns:
            - a positive integer, or
            - float('inf') if the index is infinite.
        """
        n = len(self.free_generators)
        deg = self._vertex_degrees()
        required = 2 * n

        for v, d in deg.items():
            if d != required:
                return float("inf")

        # Degree-regular with valence 2n => finite index, index = |V|
        return len(deg)

    # ---------- (4) Normality of the subgroup ----------

    def is_normal_subgroup(self):
        """
        Heuristic normality test in F_n adapted from your earlier script:

        1. If the graph does not give a finite 2n-regular covering, then H is not normal.
        2. If it is a 2n-regular covering, compare the number of loops (edges with u == v)
           at each vertex. If all vertices have the same number of loops, declare H normal.

        Returns: True if 'normal' by this criterion, otherwise False.
        """
        n = len(self.free_generators)
        deg = self._vertex_degrees()

        # Step 1: must be a finite 2n-regular covering
        if any(d != 2 * n for d in deg.values()):
            return False

        # Step 2: count loops at each vertex
        self.compress_vertices()
        loop_counts = {v: 0 for v in self.vertices}
        for e in self.edges:
            if e.u == e.v:
                loop_counts[e.u] += 1

        counts = list(loop_counts.values())
        if not counts:
            # No vertices? shouldn't happen, but be safe
            return False

        # All vertices must have same number of loops
        first = counts[0]
        return all(c == first for c in counts)

    # ------------------------------------------------------------------
    # Final set of generators from the folded graph (immersion into R_n)
    # ------------------------------------------------------------------

    def final_subgroup_generators(self):
        """
        Compute a free generating set for the subgroup represented by
        this fully folded Stallings graph.

        Returns:
            list of freely reduced words in the free generators (and their inverses).
        """
        _, _, _, basis_words, _ = self._compute_basis_from_tree()
        return basis_words



def make_color_map(free_generators):
    """
    Assign a distinct color to each generator (ignoring case).
    """
    # Use a simple palette (extend if needed)
    base_colors = [
        "tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple",
        "tab:brown", "tab:pink", "tab:gray", "tab:olive", "tab:cyan"
    ]
    if len(free_generators) > len(base_colors):
        # cycle if needed
        colors = list(itertools.islice(
            itertools.cycle(base_colors),
            len(free_generators)
        ))
    else:
        colors = base_colors[:len(free_generators)]

    cmap = {}
    for gen, col in zip(free_generators, colors):
        cmap[gen.lower()] = col
    return cmap


import os
import itertools
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
from collections import deque
from IPython.display import Image, display
import math

def polygon_with_center_layout(G, base_vertex, radius=3.0):
    """
    Place base_vertex at the origin and all other vertices on a regular
    (N-1)-gon of given radius.
    """
    nodes = list(G.nodes())
    pos = {}

    # base at center
    pos[base_vertex] = (0.0, 0.0)

    others = [v for v in nodes if v != base_vertex]
    m = len(others)
    if m == 0:
        return pos

    for i, v in enumerate(others):
        theta = 2.0 * math.pi * i / m
        x = radius * math.cos(theta)
        y = radius * math.sin(theta)
        pos[v] = (x, y)

    return pos


def draw_stallings_graph(graph: "StallingsGraph", stage: int, color_map, save_dir=None,
                         show_in_notebook=False):
    """
    Draw the Stallings graph at a given folding stage.

    Parameters
    ----------
    graph : StallingsGraph
    stage : int
        Folding stage number.
    color_map : dict
        Generator -> color.
    save_dir : str or None
        Directory to save PNG into. If None, defaults to
        "/content/drive/MyDrive".
    show_in_notebook : bool
        If True, display() the image (useful in Colab).
    """
    # We still use the NetworkX graph only for the node set + positions
    G = graph.to_networkx()

    # Layout: base at center, others on polygon
    base_rep = graph.uf.find(graph.base)
    pos = polygon_with_center_layout(G, base_rep, radius=3.0)

    # Node colors: base vertex black, others white
    node_colors = ["black" if v == base_rep else "white" for v in G.nodes()]

    plt.figure(figsize=(5, 5))

    # Draw nodes + labels
    nx.draw_networkx_nodes(
        G, pos,
        node_color=node_colors,
        edgecolors="black",
        node_size=600,
    )
    nx.draw_networkx_labels(
        G, pos,
        labels={v: str(v) for v in G.nodes()},
        font_color="black",
        font_size=12,
    )

    # ----------------------------------------------------------------
    # EDGES: use graph.edges (Edge objects), not G.edges
    # ----------------------------------------------------------------
    # graph.edges is an iterable of Edge(eid, u, v, label)
    grouped = defaultdict(list)  # key = unordered {u,v}, value = list of (u,v,label)

    for e in graph.edges:
        u, v, lbl = e.u, e.v, e.label
        key = tuple(sorted((u, v)))
        grouped[key].append((u, v, lbl))

    step = 0.3  # curvature step

    for (u0, v0), elist in grouped.items():
        # Split by direction
        forward = [(u, v, lbl) for (u, v, lbl) in elist if (u, v) == (u0, v0)]
        backward = [(u, v, lbl) for (u, v, lbl) in elist if (u, v) == (v0, u0)]

        p = len(forward)
        q = len(backward)

        # Forward edges: positive curvature, distinct magnitudes
        for i, (u, v, lbl) in enumerate(forward):
            col = color_map.get(lbl.lower(), "black")
            mag = step * (i + 1)    # 0.3, 0.6, 0.9, ...
            rad = +mag
            nx.draw_networkx_edges(
                G, pos,
                edgelist=[(u, v)],
                arrowstyle="->",
                arrowsize=15,
                edge_color=[col],
                connectionstyle=f"arc3,rad={rad}",
            )

        # Backward edges: negative curvature, magnitudes start after forwards
        for j, (u, v, lbl) in enumerate(backward):
            col = color_map.get(lbl.lower(), "black")
            mag = step * (p + j + 1)   # starts at (p+1)*step
            rad = -mag
            nx.draw_networkx_edges(
                G, pos,
                edgelist=[(u, v)],
                arrowstyle="->",
                arrowsize=15,
                edge_color=[col],
                connectionstyle=f"arc3,rad={rad}",
            )

    plt.title(f"Stallings Graph - Folding Stage {stage}")
    plt.axis("off")
    plt.tight_layout()

    if save_dir is None:
        raise ValueError("save_dir must be provided when saving images.")

    os.makedirs(save_dir, exist_ok=True)
    filename = f"fold_stage_{stage}.png"
    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path, dpi=120)
    plt.close()

    if show_in_notebook:
        display(Image(filename=save_path))

    # IMPORTANT: return the path so Flask code can build URLs
    return save_path


