# EXP-015D pilot
Executed locally. 100 trajectories per scenario, four variants, five scenarios, 1200 steps, first 100 excluded. Columns: fixed rate, global input detector, local residual adaptation, local input detector. All weight updates use target feedback after prediction. Not a strict factorial because local residual and input detector use different signals.
|Scenario|Fixed|Global|Local residual|Local input|Local input gain %|
|---|---:|---:|---:|---:|---:|
|stable|.052106|.054303|.055989|.055121|-5.79|
|switch|.108085|.098593|.098461|.102182|5.46|
|gaps|.637843|.601104|.598759|.609865|4.39|
|drift|.121204|.129619|.132611|.132040|-8.94|
|outliers|.832343|.837206|.876500|.904704|-8.69|
Paired bootstrap absolute gain intervals (local input vs fixed): stable [-.00312318,-.00290916], switch [.00527676,.00650414], gaps [.02648123,.02946976], drift [-.0112001,-.0104815], outliers [-.09704877,-.04839497].
No universal improvement. Input detector does not establish anticipation before error; residual adaptation is stronger in switching and gaps. No independent holdout or GNN training. Next: robust gating with matched controls and held-out trajectories.
