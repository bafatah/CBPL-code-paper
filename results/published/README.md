# Published aggregates

[Case-Based Prompt Learning for SO₂ Pump Scheduling](https://doi.org/10.1007/978-3-032-33865-5_16), ICCBR 2026.

* [comparison.csv](comparison.csv) transcribes the printed labels in Figure 3, with one decimal place.
* [ablation.csv](ablation.csv) transcribes Table 3, with two decimal places. The full comparison and the ablation have different column orders, as in the manuscript.

These are historical offline results from the paper. They are independent of any new run. The experiment code never reads these files, and it writes new outputs to separate directories. The authors reported a single 80/20 split of a corpus of 1,714 episodes. The exact partition, evaluation predictions, trained adapter, encoder checkpoint, measured power curves and full experimental configuration were unavailable for the reconstruction. No claim of numerical replication is made.
