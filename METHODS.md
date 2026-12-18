# ECMT-ICU implementation notes

Use this mapping to check the implementation against the training records before describing the study. The design choices below make the new version reproducible without assuming they were used for the original results.

| # | Requested item | Implementation in src/ecmt_icu |
|---|---|---|
| 1 | Three joint outcomes | model.py returns three logits in the configured order. Each output uses its own sigmoid. |
| 2 | Categorical embeddings | feature_transformer.py, one embedding per categorical predictor |
| 3 | Numerical projections | FeatureTokenizer, one affine vector per numerical feature |
| 4 | FT-Transformer backbone | EncoderBlock, pre-layer normalization and attention and feed-forward residuals |
| 5 | Shared CLS representation | SharedPrivateFTTransformer, projected shared classification token |
| 6 | Outcome-specific PC | clinical_graph.py, one PC-stable fit per task on observed training labels and predictors, Fisher Z at 0.01 |
| 7 | Clinical constraints | refine applies conditional directions from Table S2 and rejects contradictory priorities |
| 8 | Graph-derived contexts | graph_priors and the weighted sum over contextualized predictor tokens, excluding CLS |
| 9 | Outcome-specific branches | Separate linear projections of the shared vector plus the context, followed by residual functions |
| 10 | Shared attention regularization | attention_penalty uses the union of direct predictor pairs across training DAGs |
| 11 | Representation fusion | Concatenate shared and private vectors, transform and apply one linear head per task |
| 12 | Weighted BCE | train.class_weights computes observed training negatives divided by positives separately for each task |
| 13 | Outcome mask | Missing labels excluded in discovery, weighting, loss, validation scoring and test metrics |
| 14 | Nested five-fold validation | dataset.py, nested.py and cli.py use GridSearchCV within each development split and refit the winner |
| 15 | SHAP | explainability.py estimates contributions to the three fused logits using held-out rows |
| 16 | Representation sensitivity | Permute each predictor across the held-out sample and measure changes to the shared and private vectors |
| 17 | Shapley Flow | flow.py estimates directed edge credits by randomized depth-first histories and checks conservation |

## Graph construction and Table S2

Clinical rules apply only to existing adjacencies. No clinical rule forces the presence of an edge. Age precedes other predictors. Chronic health conditions and chronic dialysis each precede abnormal urea and urine output. Diagnosis precedes respiratory rate, heart rate and GCS. Surgery precedes postoperative abnormal temperature. A later outcome cannot point to an earlier predictor. Case, spaces and underscores are normalized. RR, HR and GCS are recognized. Inspect the canonical mapping in each graph metadata file.

By default, temperature is assumed postoperative and all predictors are assumed earlier than the specified outcomes. Set `temperature_postoperative` to false if the surgical direction is inappropriate. For support beginning during observation, list predictors whose timing relative to support is uncertain under `support_timing_uncertain`. For these columns PC orientation is retained if consistent with acyclicity. These settings are column-level. A mixed timing cohort may require harmonized time-specific features. Example of a custom file:

```json
{
  "aliases": {"NeuroScore": "GCSTotal"},
  "temperature_postoperative": false,
  "support_timing_uncertain": ["NeuroScore"],
  "orient_if_present": [],
  "forbidden_edges": []
}
```

PC uses encoded training columns and the task label, never other outcome values. Fisher Z on mixed or arbitrarily coded categories is an approximation. Constant predictors remain isolated nodes. PC errors stop the run. Directed edges are accepted unless cyclic. Ambiguous edges follow a deterministic topological extension with outcome last among tied nodes. S2 directions take priority, then compatible edges are retained. Conflicts and discarded edges are recorded. No causal effects are inferred.

## Equations and implementation choices

- Eqs. 1–11 use 64-dimensional embeddings, three independent encoder blocks, four heads, hidden width 128, GELU and dropout 0.15. The shared projected vector comes from the encoded CLS token. Predictors are never augmented with ground-truth outcome values.
- Eqs. 12–16 leave the raw relevance rule unspecified. For a task, an ancestor at shortest directed distance k from the outcome receives weight 1/k and unrelated predictors receive zero. Normalize the weights to sum to one and pool the encoded predictor tokens. With no ancestors, the default is a logged uniform average across all predictor tokens. Use `empty_graph_policy: error` to require a strictly positive graph-derived total. The private projection is linear. A pre-normalized two-layer residual function refines the projected sum.
- Eqs. 17–21 use a two-layer fusion MLP from 128 to 128 to 64, followed by a scalar linear head. Threshold the sigmoid at 0.5. There are no additive component logits.
- Eqs. 22–25 average weighted BCE within each task over observed rows per minibatch, then average equally across tasks with observations. An unsupported predictor pair has no direct edge in either orientation in any task DAG. For every query, sum softmax attention on unsupported predictor keys, excluding self and CLS. Average over predictor queries, heads, examples and encoder layers. The default total is BCE plus 0.05 times this differentiable penalty. Loss histories show both terms. AdamW uses weight decay 0.0001, batch size 128 and 30 epochs per fit. Gradients are clipped at norm 5.
- Eq. 26 gives codes 0–7 for complete labels. Partial labels use distinct codes with a third missing state. Rare patterns use deterministic randomized round-robin assignment. Each row appears in exactly one outer test fold. The default inner fold count is five. The paper does not supply the grid or selection metric. This implementation evaluates neural learning rates 0.001 and 0.0003, maximizing mean observed-task AUROC. Change `learning_rates` to use the documented study grid. Tasks with one validation class are omitted from that score and fits fail if no task is evaluable. Outer performance is summarized across folds. Standard deviation is not a confidence interval.

## Attribution conventions

SHAP uses Monte Carlo random feature orders with training backgrounds, defaulting to 16 held-out samples, 16 background rows and eight orderings per sample. The optional kernel mode requires an independently installed compatible shap package. Sensitivity uses one random permutation per predictor on the same held-out sample. Normalize the mean per-row RMS change by the RMS spread of the unperturbed component. Near-constant components yield undefined scores. These sampling settings are implementation choices. Increase sample sizes and check stability before drawing scientific conclusions.

Shapley Flow follows the randomized depth-first edge update scheme in [Wang, Wiens and Lundberg, AISTATS 2021](https://proceedings.mlr.press/v130/wang21b.html), [supplement, Algorithm 1](https://proceedings.mlr.press/v130/wang21b/wang21b-supp.pdf). It uses a predictive computational graph with the clinical predictor DAG and the fitted logit as the output. A training-only ridge model (alpha 1) defines each predictor node from its parents. Numeric inputs are standardized, categorical variables use one-hot vectors and argmax decoding, and sample residual inputs reconstruct both endpoints. These structural functions are modeling choices. Outcome values never enter the forward pass. Any outgoing label edges allowed by timing exceptions are omitted from the predictive flow graph.

Every predictor can enter the fitted logit. Accordingly, model-input links beyond the clinical DAG and exogenous residual edges are labeled separately. Only clinical edges enter clinical_edge_flow.csv. Do not sum the clinical subset to check completeness. For each foreground example the sum at the full sink and the sum from residual sources both equal the change from the mean sampled reference logit. The same credit can flow through several edges. Scores are signed logit changes averaged over histories, followed by signed and mean absolute summaries over examples from folds in which that edge was present. They are not percentages or intervention effects. The default samples 16 rows per fold and 16 random background/order pairs per row. Dense DAGs can require many path evaluations.

All performance estimates, figures and attributions must be regenerated from the actual study data for this implementation. The manuscript does not uniquely specify relevance weights, penalty normalization, the search grid or Shapley Flow node functions. These defaults should be reconciled with the original analysis records.
