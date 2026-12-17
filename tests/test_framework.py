"""Fast regression checks with generated inputs. Run from the repository root."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import networkx as nx
import numpy as np
import torch

from clinical_graph import graph_from_training
from data_loader import encode_fold, load_excel
from dataset import balance_test, multitask_folds
from ecmt_icu import SharedPrivateFTTransformer
from examples.make_demo import make_demo
from explainability import permutation_shap

TASKS = ["mortality", "prolonged_stay", "organ_support"]


class FrameworkTests(unittest.TestCase):
    def test_reject_missing_labels_or_predictors(self):
        args = SimpleNamespace(
            excel_path="unused.xlsx",
            sheet_name="Sheet1",
            outcome_columns=TASKS,
            drop_columns=[],
            categorical_columns=None,
        )
        for name in ("mortality", "Age"):
            df = make_demo()
            df.loc[0, name] = np.nan
            with self.subTest(column=name), patch("data_loader.pd.read_excel", return_value=df):
                with self.assertRaises(ValueError):
                    load_excel(args)

    def test_unseen_category(self):
        df = make_demo()[["SurgeryType", "Age"]].copy()
        df.loc[3, "SurgeryType"] = "unseen"
        train, test, cards, vocab = encode_fold(df, [0, 1, 2], [3], [0])
        self.assertNotIn("unseen", vocab["SurgeryType"])
        self.assertEqual(test[0, 0], 0)
        self.assertGreater(train[:, 0].min(), 0)
        self.assertEqual(cards[0], train[:, 0].max() + 1)
        self.assertEqual(test[0, 1], df.loc[3, "Age"])

    def test_folds_cover_all_rows_once(self):
        y = make_demo()[TASKS].to_numpy()
        for labels in (y, y[:13]):
            splits = list(multitask_folds(labels, 42))
            self.assertEqual(len(splits), 5)
            for train, test in splits:
                self.assertFalse(set(train) & set(test))
            held_out = np.concatenate([test for _, test in splits])
            np.testing.assert_array_equal(np.sort(held_out), np.arange(len(labels)))

    def test_balanced_subset(self):
        y = np.array([[0, 0, 0]] * 6 + [[1, 1, 1]] * 3)
        rows, status = balance_test(y, 42)
        self.assertTrue(status.startswith("exact"))
        self.assertEqual(len(set(rows)), 6)
        np.testing.assert_array_equal(y[rows].sum(0), [3, 3, 3])

    def test_graph_constraints(self):
        args = SimpleNamespace(
            graph_method="association", graph_alpha=0.05, outcome_columns=TASKS, seed=42
        )
        df = make_demo()
        features = ["Age", "GCSTotal"]
        constraints = {
            "required_edges": [["Age", "mortality"]],
            "forbidden_edges": [["GCSTotal", "mortality"]],
        }
        with TemporaryDirectory() as tmp, patch("clinical_graph.save_figure"):
            graph = graph_from_training(
                df[features].to_numpy(),
                df.mortality.to_numpy(),
                features,
                TASKS[0],
                args,
                constraints,
                Path(tmp),
            )
        self.assertTrue(nx.is_directed_acyclic_graph(graph))
        self.assertTrue(graph.has_edge("Age", "mortality"))
        self.assertFalse(graph.has_edge("GCSTotal", "mortality"))
        self.assertEqual(graph.out_degree("mortality"), 0)

    def test_private_masks_and_logit_decomposition(self):
        torch.manual_seed(1)
        args = SimpleNamespace(
            embedding_dim=8,
            num_heads=2,
            transformer_layers=1,
            private_layers=1,
            dropout=0.0,
            outcome_columns=TASKS,
        )
        graphs = [nx.DiGraph([("a", task)]) for task in TASKS]
        model = SharedPrivateFTTransformer(["a", "b"], {}, graphs, args).eval()
        self.assertFalse(model.mask_0[2, 0].item())
        self.assertTrue(model.mask_0[2, 1].item())
        with torch.no_grad():
            total, shared, private = model(torch.tensor([[1.0, 2.0], [1.0, 9.0]]), components=True)
        torch.testing.assert_close(total, shared + private)
        torch.testing.assert_close(private[0], private[1])

    def test_shap_local_accuracy(self):
        weights = np.arange(18).reshape(2, 9)

        def predict(x):
            return x @ weights

        x = np.array([[2.0, 1.0], [3.0, 4.0]])
        values, base = permutation_shap(predict, np.zeros_like(x), x, 8, 42)
        np.testing.assert_allclose(values.sum(1) + base, predict(x))


if __name__ == "__main__":
    unittest.main()
