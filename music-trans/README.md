# Music transcription

[文献目录 · AMT 筛选](https://zhanh-he.github.io/RL-paper-reading/?domain=AMT) · [AMT live experiments](https://zhanh-he.github.io/RL-paper-reading/amt/demos/) · [AMT update requests](../upd_request/amt/) · [Literature source table](../platform/data/literature.csv)

The [AMT experiment page](https://zhanh-he.github.io/RL-paper-reading/amt/demos/) leads with [real score benchmarks](score-bench/README.md): SheetSage2 on 10 GTZAN recordings and DuET on 8 complete ASAP test works, with small-data duration-head SFT / note-action GRPO controls. Dataset Protocol / Models / Rewards distinguish completed measurements from proposed full-sequence RL. [Publishing instructions](../platform/docs/AMT_EXPERIMENTS.md) describe the source manifest. Existing Choral and MuScriptor replay stays available in the historical demo.

Transcription experiments turn audio into symbolic notes. [Multi-instrument](multi-inst/README.md) measures instrument-aware note detection; [choral singing](choral-singing/README.md) measures SATB voice assignment and note boundaries. Both need source-disjoint train/dev/test splits and note-level independent evaluation. They share a task family, not a reward formula: an instrument label is not automatically an S/A/T/B voice label.

Each task has its own model adapters, rewards and DPO/GRPO run records. Published MuScriptor results are background evidence, not a local result in this repository.
