# Graph audit report

- Nodes: 3327 · Edges: 9104 · Features: 3703
- Integrity health score: **100/100** (0 errors, 3 warnings)
- Splits: train 120, val 500, test 1000
- Homophily: edge 0.736, node 0.717, adjusted 0.671
- Mean distinct neighbours (undirected, no loops): 2.7364
- Only integrity errors deduct points (25 each). Missing inputs limit coverage.

| Level | Group | Check | Finding |
|---|---|---|---|
| warning | Statistical diagnostics | Duplicated feature columns | 78 column(s) are exact copies of an earlier column. |
| warning | Statistical diagnostics | Nodes with all-zero features | 15 node(s) have an all-zero feature vector. |
| warning | Statistical diagnostics | Matching features and labels across splits | 1 test node(s) match a distinct training node. This can be legitimate for nodes with different neighbourhoods. |
| info | Structural properties | Isolated nodes | 48 of 3327 nodes (1.4%) have no distinct neighbours. A GNN can only use their own features. |
| info | Structural properties | Self-loops | No self-loops. Many layers add them internally, but check that yours does. |
| info | Structural properties | Duplicate edges | No duplicate directed edges. |
| info | Structural properties | Graph is undirected | Edges are symmetric. |
| info | Structural properties | Connected components | 438 connected component(s); the largest holds 2120 of 3327 nodes (63.7%). |
| info | Structural properties | Degree distribution | Distinct neighbours (ignoring direction): min 0, median 2, mean 2.74, max 99. |
| info | Data integrity | NaN / Inf in features | All feature values are finite. |
| info | Statistical diagnostics | Nodes in no split | 1707 node(s) belong to no split. They still take part in message passing, which is standard in transductive settings but worth being aware of. |
| info | Structural properties | Test nodes with no train neighbour | 904 test node(s) (90.4% of test) have no direct neighbour in the training set. Multi-hop paths may still connect them. |
| info | Structural properties | Label homophily | Edge homophily 0.736, node homophily 0.717, class-adjusted 0.671 (chance level 0.197). |

## Suggested fixes

- **Duplicated feature columns** — Drop the copies; duplicated features get double weight.
- **Nodes with all-zero features** — Check for missing data that was filled with zeros.
- **Matching features and labels across splits** — Check node identities and provenance before deduplicating.
- **Isolated nodes** — Check whether these nodes lost their edges during preprocessing, or drop them if they carry no signal.
- **Self-loops** — If your layer does not add self-loops itself, node features are lost after the first aggregation.
- **Connected components** — Nodes outside the main component never exchange information with it. That is fine if expected, suspicious if not.
- **Test nodes with no train neighbour** — Interpret this count alongside training coverage, graph density and the number of message-passing layers.
