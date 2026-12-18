# EXP-015B/C replay
Both archived Python scripts were executed locally and reproduced the previously reported means (rounded to five decimals).

| Scenario | B no memory | B time | B contact | B dual | C no memory | C time | C contact | C dual | C adaptive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stable | .26414 | .05766 | .05422 | .05347 | .26876 | .05809 | .05445 | .05376 | .05435 |
| switch | .26417 | .09908 | .11429 | .10446 | .26709 | .10010 | .11596 | .10581 | .10520 |
| gaps | .77490 | .60689 | .65711 | .62723 | .79014 | .61605 | .66706 | .63686 | .62781 |

C paired bootstrap intervals for absolute improvement over best single memory: stable [-0.00003904,0.00024214], switch [-0.00547161,-0.00475117], gaps [-0.01240077,-0.01108252]. Synthetic pilots; no universal advantage. Delayed target feedback is available. These are reliability estimators, not trained GNNs. Replay confirms reported means, not external validity. First 100 steps excluded from scoring.
