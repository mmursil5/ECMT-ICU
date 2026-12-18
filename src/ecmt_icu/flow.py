"""Monte Carlo Shapley Flow on a predictive computational graph.

Wang, Wiens & Lundberg, AISTATS 2021, supplementary Algorithm 1.
https://proceedings.mlr.press/v130/wang21b.html
The sink is the actual fitted logit, not the observed label. All features feed
the logit. Extra sink edges are flagged separately from the clinical DAG.
"""

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .train import predict_logits
from .utils import slug


class FlowGraph:
    """Training-only structural approximations plus exogenous residual inputs.

    Numeric values are standardized, nominal values one-hot encoded. Each
    node is a linear ridge function of parent values plus a sample-specific
    residual. Nominal nodes decode by argmax to stay within the vocabulary.
    Residuals make both endpoints exact, even though intermediate values
    depend on the chosen structural functions.
    """

    def __init__(self, train, features, cards, graph):
        self.names = list(features)
        self.n = len(features)
        self.cards = dict(cards)
        self.means = train.astype(float).mean(axis=0)
        self.scale = train.astype(float).std(axis=0)
        self.scale[self.scale < 1e-10] = 1
        indices = {f: i for i, f in enumerate(features)}
        dag = nx.relabel_nodes(graph.subgraph(features), indices)
        self.children = {j: [*dag.successors(j), self.n] for j in range(self.n)}
        self.parents = {j: list(dag.predecessors(j)) for j in range(self.n)}
        encoded = [self.encode(j, train[:, j]) for j in range(self.n)]
        self.coef = {}
        for j, parents in self.parents.items():
            if not parents:
                continue
            design = np.column_stack([encoded[i] for i in parents])
            coef = Ridge(alpha=1.0).fit(design, encoded[j]).coef_.reshape(-1, design.shape[1]).T
            k = 0
            for i in parents:
                width = encoded[i].shape[1]
                self.coef[i, j] = coef[k : k + width]
                k += width

    def encode(self, j, values):
        values = np.atleast_1d(values)
        if j in self.cards:
            return np.eye(self.cards[j])[values.astype(int)]
        return ((values.astype(float) - self.means[j]) / self.scale[j])[:, None]

    def trace(self, base, foreground, rng):
        """Record a randomized depth-first history of edge deliveries.

        Messages are local to edges. Sending a new value down one branch
        does not change a sibling branch until its own message is delivered.
        """
        n = self.n
        start = [self.encode(j, base[j])[0] for j in range(n)]
        finish = [self.encode(j, foreground[j])[0] for j in range(n)]
        # Intercepts cancel because changes are measured from the reference.
        residual = [finish[j] - start[j] for j in range(n)]
        for (i, j), w in self.coef.items():
            residual[j] -= (finish[i] - start[i]) @ w
        states = [v.copy() for v in start]
        raw = [v.copy() for v in start]
        messages = {(i, j): start[i] for i, j in self.coef}
        sink = np.asarray(base, dtype=float).copy()
        inputs, paths = [sink.copy()], []

        def update(i, delta, path):
            raw[i] += delta
            current = raw[i].copy()
            if i in self.cards:
                current = np.eye(self.cards[i])[current.argmax()]
            if np.array_equal(current, states[i]):
                return
            states[i] = current
            for dest in rng.permutation(self.children[i]):
                j = int(dest)
                route = path + [(i, j)]
                if j == n:
                    sink[i] = (
                        current.argmax()
                        if i in self.cards
                        else (current[0] * self.scale[i] + self.means[i])
                    )
                    inputs.append(sink.copy())
                    paths.append(route)
                else:
                    old = messages[i, j]
                    messages[i, j] = current
                    update(j, (current - old) @ self.coef[i, j], route)

        for root in rng.permutation(n):
            i = int(root)
            update(i, residual[i], [(-1, i)])
        if not np.allclose(inputs[-1], foreground, rtol=1e-5, atol=1e-6):
            raise RuntimeError("Shapley Flow history did not reconstruct the foreground row.")
        inputs[-1] = np.asarray(foreground, dtype=float)
        return np.asarray(inputs, dtype=np.float32), paths

    def attribute(self, base, foreground, rng, predict):
        inputs, paths = self.trace(base, foreground, rng)
        values = np.asarray(predict(inputs), dtype=float).ravel()
        if values.size != len(inputs) or not np.isfinite(values).all():
            raise ValueError("Expected one finite logit per graph state.")
        credit = {edge: 0.0 for edge in self.coef}
        credit.update({(i, self.n): 0.0 for i in range(self.n)})
        credit.update({(-1, i): 0.0 for i in range(self.n)})
        for delta, path in zip(np.diff(values), paths):
            for edge in path:
                credit[edge] += delta
        return credit, values[0], values[-1]


def explain_edges(fitted, train, test, test_ids, a, fold, out):
    rng = np.random.default_rng(a.seed + fold + 10000)
    examples = rng.choice(len(test), min(a.flow_samples, len(test)), replace=False)
    records, checks = [], []
    for t, task in enumerate(a.outcome_columns):
        graph = fitted.graphs_[t]
        names = list(fitted.names_)
        flow = FlowGraph(train, names, fitted.cards_, graph)

        def predict(z, task_index=t):
            return predict_logits(fitted.model_, z, fitted.device)[:, task_index]

        for k in examples:
            accum = {}
            refs, targets = [], []
            for _ in range(a.flow_permutations):
                bg = train[rng.integers(len(train))]
                credit, ref, value = flow.attribute(bg, test[k], rng, predict)
                refs.append(ref)
                targets.append(value)
                for edge, contribution in credit.items():
                    accum[edge] = accum.get(edge, 0.0) + contribution / a.flow_permutations
            delta = np.mean(targets) - np.mean(refs)
            sink_sum = sum(v for (i, j), v in accum.items() if j == flow.n)
            source_sum = sum(v for (i, j), v in accum.items() if i == -1)
            if not np.allclose([sink_sum, source_sum], delta, atol=1e-5):
                raise RuntimeError("Shapley Flow failed source/sink conservation.")
            checks.append(
                dict(
                    task=task,
                    row_id=test_ids[k],
                    mean_background_logit=np.mean(refs),
                    foreground_logit=np.mean(targets),
                    source_sum=source_sum,
                    sink_sum=sink_sum,
                )
            )
            for (i, j), amount in accum.items():
                u = names[i] if i >= 0 else "exogenous"
                v = names[j] if j < flow.n else task
                kind = (
                    "residual" if i < 0 else ("clinical" if graph.has_edge(u, v) else "model_input")
                )
                records.append(
                    dict(
                        fold=fold,
                        task=task,
                        row_id=test_ids[k],
                        source=u,
                        target=v,
                        edge_type=kind,
                        flow_logit=amount,
                    )
                )
        # Scores may vary across folds because the fitted graphs vary.
        display = graph.copy()
        display.remove_edges_from(list(display.out_edges(task)))
        for u, v in display.edges:
            values = [
                r["flow_logit"]
                for r in records
                if r["task"] == task
                and r["source"] == u
                and r["target"] == v
                and r["edge_type"] == "clinical"
            ]
            display.edges[u, v]["mean_abs_logit"] = float(np.mean(np.abs(values)))
        nx.write_graphml(display, str(out / f"{slug(task)}_flow.graphml"))
    pd.DataFrame(checks).to_csv(out / "flow_conservation.csv", index=False)
    result = pd.DataFrame(records)
    result.to_csv(out / "edge_flows.csv", index=False)
    return result


def summarize(values, out):
    values = values.copy()
    values["magnitude"] = values.flow_logit.abs()
    stats = values.groupby(["task", "source", "target", "edge_type"], as_index=False).agg(
        mean_signed_logit=("flow_logit", "mean"),
        mean_abs_logit=("magnitude", "mean"),
        folds_present=("fold", "nunique"),
        n=("row_id", "size"),
    )
    stats.to_csv(out / "edge_flow_summary.csv", index=False)
    stats[stats.edge_type == "clinical"].to_csv(out / "clinical_edge_flow.csv", index=False)
