"""Construct an outcome-specific graph from training data and clinical constraints."""

from __future__ import annotations

import json
import logging
import re

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .plotting import plt, save_figure
from .utils import slug

LOG = logging.getLogger("icu")


def default_tier(name):
    s = re.sub(r"[^a-z0-9]+", "_", name.lower())
    if s in {"age", "sex", "gender", "ethnicity", "race"}:
        return 0
    if any(k in s for k in ["chronic", "comorbid", "diabetes", "copd", "history"]):
        return 1
    if any(k in s for k in ["ventilat", "vasopressor", "dialysis", "treatment"]):
        return 3
    return 2


def graph_from_training(x, y, features, outcome, a, constraints, out):
    """Outcome-specific discovery uses training rows and THIS outcome only."""
    names = list(features) + [outcome]
    data = np.column_stack([x, y]).astype(float)
    # Constants stay as isolated graph nodes and remain model predictors.
    active = np.flatnonzero(np.ptp(data, axis=0) > 0)
    directed, unresolved, method = [], [], "association_fallback"
    if a.graph_method == "pc" and len(active) > 1:
        try:
            from causallearn.search.ConstraintBased.PC import pc

            cg = pc(
                data[:, active],
                alpha=a.graph_alpha,
                indep_test=a.ci_test,
                stable=True,
                show_progress=False,
                node_names=[names[i] for i in active],
            )
            matrix = cg.G.graph
            for i in range(len(active)):
                for j in range(i + 1, len(active)):
                    u, v = names[active[i]], names[active[j]]
                    left, right = matrix[i, j], matrix[j, i]
                    if left == -1 and right == 1:
                        directed.append((u, v))
                    elif left == 1 and right == -1:
                        directed.append((v, u))
                    elif left != 0 or right != 0:
                        unresolved.append((u, v))
            method = "PC_CPDAG_with_heuristic_DAG_extension"
            np.save(out / f"{slug(outcome)}_pc_endpoint_matrix.npy", matrix)
            (out / f"{slug(outcome)}_pc_node_order.json").write_text(
                json.dumps([names[i] for i in active], indent=2)
            )
        except Exception as exc:
            LOG.warning("PC unavailable/failed for %s: %s; association fallback.", outcome, exc)
    if method == "association_fallback":
        pairs = []
        for k, i in enumerate(active):
            for j in active[k + 1 :]:
                stat = spearmanr(data[:, i], data[:, j])
                if np.isfinite(stat.pvalue):
                    pairs.append((float(stat.pvalue), names[i], names[j]))
        # Bonferroni threshold; association is not causal discovery.
        unresolved = [(u, v) for p, u, v in pairs if p <= a.graph_alpha / max(1, len(pairs))]
    dag = nx.DiGraph()
    dag.add_nodes_from(names)
    dropped = []
    for u, v in directed:
        if nx.has_path(dag, v, u):
            dropped.append([u, v])
        else:
            dag.add_edge(u, v, source="PC_directed")
    # Keep directed PC edges; use current topological order to orient unresolved edges.
    order = {n: i for i, n in enumerate(nx.lexicographical_topological_sort(dag))}
    for u, v in unresolved:
        if order[u] > order[v]:
            u, v = v, u
        dag.add_edge(u, v, source="unresolved_heuristic")
    tiers = {n: constraints.get("tiers", {}).get(n, default_tier(n)) for n in features}
    tiers[outcome] = 4
    required = [
        tuple(e) for e in constraints.get("required_edges", []) if all(n in names for n in e)
    ]
    forbidden = set(tuple(e) for e in constraints.get("forbidden_edges", []))

    # All outcomes are sinks. Baseline and chronic-state tiers cannot be caused
    # by later tiers. Same-tier edges are allowed, subject to acyclicity.
    def allowed(u, v):
        return u != outcome and tiers[u] <= tiers[v] and (u, v) not in forbidden

    hybrid = nx.DiGraph()
    hybrid.add_nodes_from(names)
    for u, v in required:
        if not allowed(u, v) or nx.has_path(hybrid, v, u):
            raise ValueError(f"Conflicting clinical required edge: {(u, v)}")
        hybrid.add_edge(u, v, source="user_required")
    for u, v in dag.edges:
        if not allowed(u, v):
            u, v = v, u
        if allowed(u, v) and not nx.has_path(hybrid, v, u):
            hybrid.add_edge(u, v, source="discovery_plus_tier_rules")
    # Illustrative, name-based hypotheses. These are structural priors, not
    # literature-certified edges or evidence of an intervention effect.
    hints = (
        ["resp", "oxygen", "spo2", "pao2"]
        if a.outcome_columns.index(outcome) == 2
        else ["gcs", "neuro", "conscious"]
        if a.outcome_columns.index(outcome) == 0
        else ["severity", "sofa", "apache"]
    )
    for n in features:
        if any(k in n.lower() for k in hints) and allowed(n, outcome):
            if not hybrid.has_edge(n, outcome):
                hybrid.add_edge(n, outcome, source="illustrative_clinical_hypothesis")
    assert nx.is_directed_acyclic_graph(dag) and nx.is_directed_acyclic_graph(hybrid)
    metadata = {
        "method": method,
        "tiers": tiers,
        "unresolved_edges": unresolved,
        "dropped_conflicting_PC_edges": dropped,
        "clinical_rules": "editable tier/name hypotheses; not validated causal knowledge",
    }
    (out / f"{slug(outcome)}_graph_metadata.json").write_text(json.dumps(metadata, indent=2))
    for label, graph in [("data_driven", dag), ("hybrid", hybrid)]:
        base = out / f"{slug(outcome)}_{label}_dag"
        nx.write_graphml(graph, str(base.with_suffix(".graphml")))
        pd.DataFrame(
            [(u, v, d["source"]) for u, v, d in graph.edges(data=True)],
            columns=["source_node", "target_node", "provenance"],
        ).to_csv(base.with_suffix(".csv"), index=False)
        plt.figure(figsize=(max(9, len(names) * 0.3), max(7, len(names) * 0.23)))
        pos = nx.spring_layout(graph, seed=a.seed)
        colors = ["#dc7b64" if n == outcome else "#91b9d1" for n in names]
        nx.draw_networkx(
            graph, pos, node_color=colors, node_size=1000, font_size=7, arrowsize=15, width=0.8
        )
        plt.title(f"{outcome}: {label.replace('_', ' ')}\n{method}")
        plt.axis("off")
        save_figure(base)
    return hybrid
