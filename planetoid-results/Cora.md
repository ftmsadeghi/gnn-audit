# Graph audit report

- Nodes: 2708 · Edges: 10556 · Features: 1433
- Integrity health score: **100/100** (0 errors, 4 warnings)
- Splits: train 140, val 500, test 1000
- Homophily: edge 0.810, node 0.825, adjusted 0.771
- Mean distinct neighbours (undirected, no loops): 3.8981
- Only integrity errors deduct points (25 each). Missing inputs limit coverage.

| Level | Group | Check | Finding |
|---|---|---|---|
| warning | Statistical diagnostics | Constant feature columns | 1 feature column(s) never change value and carry no information. |
| warning | Statistical diagnostics | Duplicated feature columns | 1 column(s) are exact copies of an earlier column. |
| warning | Statistical diagnostics | Class distribution shift | Class 3 makes up 14.3% of train but 31.9% of test. Check whether this shift matches the evaluation design. |
| warning | Statistical diagnostics | Matching features and labels across splits | 1 test node(s) match a distinct training node. This can be legitimate for nodes with different neighbourhoods. |
| info | Structural properties | Isolated nodes | Every node has a distinct neighbour. |
| info | Structural properties | Self-loops | No self-loops. Many layers add them internally, but check that yours does. |
| info | Structural properties | Duplicate edges | No duplicate directed edges. |
| info | Structural properties | Graph is undirected | Edges are symmetric. |
| info | Structural properties | Connected components | 78 connected component(s); the largest holds 2485 of 2708 nodes (91.8%). |
| info | Structural properties | Degree distribution | Distinct neighbours (ignoring direction): min 1, median 3, mean 3.90, max 168. |
| info | Data integrity | NaN / Inf in features | All feature values are finite. |
| info | Statistical diagnostics | Nodes in no split | 1068 node(s) belong to no split. They still take part in message passing, which is standard in transductive settings but worth being aware of. |
| info | Structural properties | Test nodes with no train neighbour | 789 test node(s) (78.9% of test) have no direct neighbour in the training set. Multi-hop paths may still connect them. |
| info | Structural properties | Label homophily | Edge homophily 0.810, node homophily 0.825, class-adjusted 0.771 (chance level 0.170). |

## Suggested fixes

- **Constant feature columns** — Drop them; they only add parameters.
- **Duplicated feature columns** — Drop the copies; duplicated features get double weight.
- **Class distribution shift** — Consider a stratified split, or report balanced accuracy / macro-F1.
- **Matching features and labels across splits** — Check node identities and provenance before deduplicating.
- **Self-loops** — If your layer does not add self-loops itself, node features are lost after the first aggregation.
- **Connected components** — Nodes outside the main component never exchange information with it. That is fine if expected, suspicious if not.
- **Test nodes with no train neighbour** — Interpret this count alongside training coverage, graph density and the number of message-passing layers.
