"""Fold-local PC discovery and conditional edge orientations from Supplementary Table S2."""

from __future__ import annotations

import json
import re

import networkx as nx
import numpy as np
import pandas as pd

from .plotting import plt, save_figure
from .utils import slug

# Canonical names ignore case, spaces and underscores. Edges are never inserted.
S2 = {
    "chronichealthconditions": {"ureaabnormal", "urineoutput"},
    "ischronicdialysis": {"ureaabnormal", "urineoutput"},
    "diagnosisdiseasecategory": {"respiratoryrate", "heartrate", "gcstotal"},
    "surgerytype": {"temperatureabnormal"},
}
ALIASES = {
    "rr": "respiratoryrate",
    "hr": "heartrate",
    "gcs": "gcstotal",
    "gcstotalscore": "gcstotal",
    "urineoutput24h": "urineoutput",
    "diagnosiscategory": "diagnosisdiseasecategory",
    "abnormalurea": "ureaabnormal",
    "abnormaltemperature": "temperatureabnormal",
}


def canonical(name):
    key = re.sub("[^a-z0-9]", "", name.lower())
    return ALIASES.get(key, key)


def validate_rules(features, outcomes, constraints):
    allowed = {
        "aliases",
        "temperature_postoperative",
        "support_timing_uncertain",
        "orient_if_present",
        "forbidden_edges",
    }
    unknown = set(constraints) - allowed
    if unknown:
        raise ValueError(f"Unknown rules {unknown}. S2 never forces an edge. See README.")
    if not isinstance(constraints.get("temperature_postoperative", True), bool):
        raise TypeError("temperature_postoperative must be a JSON boolean.")
    specified = set(constraints.get("aliases", {})) | set(
        constraints.get("support_timing_uncertain", [])
    )
    if not specified <= set(features):
        raise ValueError(f"Unknown predictor(s): {specified - set(features)}")
    known = set(features) | set(outcomes)
    for key in ("orient_if_present", "forbidden_edges"):
        for edge in constraints.get(key, []):
            if len(edge) != 2 or edge[0] == edge[1] or not set(edge) <= known:
                raise ValueError(f"Invalid {key} pair {edge}")
            if all(v in outcomes for v in edge):
                raise ValueError("Outcome pairs are not permitted.")


def refine(dag, features, outcome, outcomes, constraints):
    """Prioritize S2 orientations, then retain compatible discovery edges."""
    validate_rules(features, outcomes, constraints)
    aliases = constraints.get("aliases", {})
    keys = {f: canonical(aliases.get(f, f)) for f in features}
    uncertain = (
        set(constraints.get("support_timing_uncertain", [])) if outcome == outcomes[2] else set()
    )
    restricted = set(map(tuple, constraints.get("forbidden_edges", [])))
    restricted.update((v, u) for u, v in constraints.get("orient_if_present", []))

    def rule(u, v):
        if u == outcome:
            return False
        if v == outcome:
            return u not in uncertain
        a, b = keys[u], keys[v]
        if a == "surgerytype" and not constraints.get("temperature_postoperative", True):
            return False
        return a == "age" or b in S2.get(a, set())

    priority, free, dropped = [], [], []
    for u, v in dag.edges:
        uv = rule(u, v) or (v, u) in restricted
        vu = rule(v, u) or (u, v) in restricted
        if uv and vu:
            if (u, v) in restricted and (v, u) in restricted:
                dropped.append((u, v, "both_forbidden"))
                continue
            raise ValueError(f"Contradictory orientation constraints for {u} and {v}.")
        if uv or vu:
            priority.append((v, u) if vu else (u, v))
        else:
            free.append((u, v))
    graph = nx.DiGraph()
    graph.add_nodes_from(dag)
    for u, v in priority:
        if nx.has_path(graph, v, u):
            raise ValueError("Clinical direction constraints form a cycle.")
        graph.add_edge(u, v, source="conditional_orientation")
    for u, v in free:
        if nx.has_path(graph, v, u):
            dropped.append((u, v, "cycle"))
        else:
            graph.add_edge(u, v, source=dag.edges[u, v].get("source", "discovery"))
    return graph, dropped


def graph_from_training(x, y, features, outcome, a, constraints, out=None):
    from causallearn.search.ConstraintBased.PC import pc

    observed = np.isfinite(y)
    data = np.column_stack((x[observed], y[observed])).astype(float)
    names = list(features) + [outcome]
    active = np.flatnonzero(np.ptp(data, axis=0) > 0)
    if len(active) < 2 or np.unique(y[observed]).size < 2:
        raise ValueError(f"PC needs both classes and a variable predictor for {outcome}.")
    active_names = [names[i] for i in active]
    try:
        matrix = pc(
            data[:, active],
            alpha=a.graph_alpha,
            indep_test="fisherz",
            stable=True,
            show_progress=False,
            node_names=active_names,
        ).G.graph
    except Exception as exc:
        raise RuntimeError(
            f"PC failed for {outcome}. Check training data and collinearity."
        ) from exc
    dag = nx.DiGraph()
    dag.add_nodes_from(names)
    unresolved, dropped = [], []
    for i, u in enumerate(active_names):
        for j in range(i + 1, len(active_names)):
            v = active_names[j]
            pair = (matrix[i, j], matrix[j, i])
            if pair in [(-1, 1), (1, -1)]:
                parent, child = (u, v) if pair == (-1, 1) else (v, u)
                if nx.has_path(dag, child, parent):
                    dropped.append((parent, child, "directed_cycle"))
                else:
                    dag.add_edge(parent, child, source="PC_directed")
            elif pair != (0, 0):
                unresolved.append((u, v))
    order = {
        node: i
        for i, node in enumerate(
            nx.lexicographical_topological_sort(dag, key=lambda v: (v == outcome, v))
        )
    }
    for u, v in unresolved:
        src, dst = (u, v) if order[u] < order[v] else (v, u)
        dag.add_edge(src, dst, source="topological_resolution")
    chosen, removed = refine(dag, features, outcome, a.outcome_columns, constraints)
    dropped.extend(removed)
    if out is not None:
        base = slug(outcome)
        np.save(out / f"{base}_pc_endpoint_matrix.npy", matrix)
        metadata = dict(
            method="PC_stable",
            n_observed_training_rows=int(observed.sum()),
            active_nodes=active_names,
            canonical_features={
                f: canonical(constraints.get("aliases", {}).get(f, f)) for f in features
            },
            outcome_ancestors=sorted(nx.ancestors(chosen, outcome)),
            alpha=a.graph_alpha,
            ci_test="fisherz",
            unresolved_edges=unresolved,
            dropped=dropped,
            applied_constraints=constraints,
        )
        (out / f"{base}_graph_metadata.json").write_text(json.dumps(metadata, indent=2))
        for label, g in [("data_driven", dag), ("selected", chosen)]:
            path = out / f"{base}_{label}_dag"
            nx.write_graphml(g, str(path.with_suffix(".graphml")))
            pd.DataFrame(
                [(u, v, d["source"]) for u, v, d in g.edges(data=True)],
                columns=["source_node", "target_node", "provenance"],
            ).to_csv(path.with_suffix(".csv"), index=False)
            if label == "selected":
                plt.figure(figsize=(11, 8))
                nx.draw_networkx(
                    g,
                    nx.spring_layout(g, seed=a.seed),
                    node_color="#add8ed",
                    font_size=7,
                    arrowsize=14,
                )
                plt.title(f"{outcome} – PC with conditional direction rules")
                save_figure(path)
    return chosen
