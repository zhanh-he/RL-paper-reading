# SongEval / SongBench: genre analysis (2026-11-30)

## Figures to use

| Question | Figure | Data and interpretation |
|---|---|---|
| What does SongBench score on genre-balanced real recordings? | [500-track MTG-Jamendo figure](songbench/songbench_mtg_500.png) · [PDF](songbench/songbench_mtg_500.pdf) · [30-track pilot](songbench/songbench_mtg_30.png) | 500 full recordings, 50 per each of 10 genres. Independently sampled, not the ISMIR authors' track list. Musicality and seven-dimension mean. |
| How does SongEval training supervision vary by genre? | [Training labels](songeval/songeval_genre_training_labels.png) · [PDF](songeval/songeval_genre_training_labels.pdf) | Reported counts and means for the 2,399-item source collection; separate local 189/149-item sample distributions using proxy genre. |
| How do SongEval heads score the same held-out recordings? | [Matched holdout](songeval/songeval_genre_distribution.png) · [PDF](songeval/songeval_genre_distribution.pdf) | Same 48 public SongEval songs: expert scores, original release, locally trained MSE, locally trained Focal + GroupReg. Not the external MTG/M6 test; original checkpoint overlap with these 48 is unknown. |
| How did the local training-group errors evolve? | [Paper observation window](songeval/fig3_reference.png) · [Full fixed scale](songeval/fig3_full.png) · [Full auto scale](songeval/fig3_adaptive.png) | Both local arms used 149 training songs and 4,470 updates, with proxy genre. These are measured local traces, not author checkpoints. |
| How did SongBench score public SongEval audio? | [Musicality](songbench/songbench_genre_musicality.png) · [Mean7](songbench/songbench_genre_mean7.png) · [Matched 48, Mean7](songbench/songbench_genre_mean7_matched48.png) | The first two plots use the same 237-song exploratory subset; the third uses the 48-song SongEval holdout. None is Tencent's training or official test data. |

## Keep the datasets separate

- Original [SongEval](https://arxiv.org/html/2505.10793v1#S4.SS1) reports 2,199 training songs from its 2,399-song dataset. The [ISMIR Figure 2](https://arxiv.org/html/2607.13903v1#S3) uses 500 MTG-Jamendo and 1,000 M6 external examples for its SongEval diagnosis.
- [Tencent SongBench](https://arxiv.org/html/2604.25937v1#S3) reports a 95:5 split of 11,717 curated songs, plus a separate 352-song generated OOD test. We found no public training manifest with track-level genre labels and expert scores. No plot here claims to show its training genre distribution.
- MTG genre means describe scorer behavior. No matched human quality scores were available for the MTG sample, so differences between genres do not establish bias. Distinct scoring scales are not directly subtractable.

Author figure crops are in [paper-reference](paper-reference/) with [attribution and license](paper-reference/ATTRIBUTION.md). Main sources: [Tencent SongBench release](https://github.com/Tencent/SongBench), [ASLP-lab SongEval](https://huggingface.co/datasets/ASLP-lab/SongEval), [MTG-Jamendo metadata and audio licenses](https://github.com/MTG/mtg-jamendo-dataset).
