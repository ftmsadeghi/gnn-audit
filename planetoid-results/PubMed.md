# Graph audit report

- Nodes: 19717 · Edges: 88648 · Features: 500
- Integrity health score: **100/100** (0 errors, 1 warnings)
- Splits: train 60, val 500, test 1000
- Homophily: edge 0.802, node 0.792, adjusted 0.686
- Mean distinct neighbours (undirected, no loops): 4.4960
- Only integrity errors deduct points (25 each). Missing inputs limit coverage.

| Level | Group | Check | Finding |
|---|---|---|---|
| warning | Statistical diagnostics | Class distribution shift | Class 0 makes up 33.3% of train but 18.0% of test. Check whether this shift matches the evaluation design. |
| info | Structural properties | Isolated nodes | Every node has a distinct neighbour. |
| info | Structural properties | Self-loops | No self-loops. Many layers add them internally, but check that yours does. |
| info | Structural properties | Duplicate edges | No duplicate directed edges. |
| info | Structural properties | Graph is undirected | Edges are symmetric. |
| info | Structural properties | Connected components | 1 connected component(s); the largest holds 19717 of 19717 nodes (100.0%). |
| info | Structural properties | Degree distribution | Distinct neighbours (ignoring direction): min 1, median 2, mean 4.50, max 171. |
| info | Data integrity | NaN / Inf in features | All feature values are finite. |
| info | Statistical diagnostics | Nodes in no split | 18157 node(s) belong to no split. They still take part in message passing, which is standard in transductive settings but worth being aware of. |
| info | Structural properties | Test nodes with no train neighbour | 981 test node(s) (98.1% of test) have no direct neighbour in the training set. Multi-hop paths may still connect them. |
| info | Structural properties | Label homophily | Edge homophily 0.802, node homophily 0.792, class-adjusted 0.686 (chance level 0.371). |
| info | Statistical diagnostics | Exact duplicates across train and test | No distinct matches found among finite rows. |

## Suggested fixes

- **Class distribution shift** — Consider a stratified split, or report balanced accuracy / macro-F1.
- **Self-loops** — If your layer does not add self-loops itself, node features are lost after the first aggregation.
- **Test nodes with no train neighbour** — Interpret this count alongside training coverage, graph density and the number of message-passing layers.
