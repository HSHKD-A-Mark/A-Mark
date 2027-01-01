# HSHKD A-Mark (Mark3.2.0)

English | [한국어](README.ko.md)

A-Mark classifies 15-second residential audio clips into five inter-floor noise types and `others`. A single
student learns from cross-entropy on a few labeled clips and from a KL term toward the combined scores of five
binary teachers on labeled and unlabeled clips. The paper calls this hard-soft hybrid knowledge distillation. Each
teacher detects one noise type and is trained in
[A-Mark-binary-teachers](https://github.com/HSHKD-A-Mark/A-Mark-binary-teachers).

Su Jin Ahn, Young Min Jeon, Jea Pil Ko, Ji Su Park. HSHKD A-Mark: An Audio Classification Model with Hard-Soft
Hybrid Knowledge Distillation. In Proceedings of CSA 2025, Lecture Notes in Electrical Engineering, vol. 1583,
Springer Singapore, 2026. https://doi.org/10.1007/978-981-95-7896-2_41

## Classes

The student predicts six classes, `thumping`, `water_sound`, `drill_sound`, `hammer_sound`, `human_voice` and
`others`. The class of each labeled and test clip is given by its folder name.

## Results of the paper weights (v1)

We evaluated the paper weights `student_model_mark3.2.0.pth` on the v1 test set of 120 clips, scoring five
one-second segments per clip. The resulting confusion matrix matches Figure 5 of the paper in every cell.

| Task | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| Six classes | 0.7100 | 0.7896 | 0.7100 | 0.6929 |
| Inter-floor noise (five classes) vs `others` | 0.8633 | 0.9860 | 0.8480 | 0.9118 |

In the binary task the five noise types form the positive class, and precision, recall and F1 refer to that class
(TP 424, FN 76, FP 6, TN 94).

## Results of the v2 retraining

To check whether the results of the paper hold on newly collected data, we retrained the teachers and the student
on v2 five times, with seeds 42, 1, 2, 3 and 4. Each run executes
[`notebooks/A-Mark_v2_학습.ipynb`](notebooks/A-Mark_v2_학습.ipynb) on Google Colab (Tesla T4, driver 580.82.07, PyTorch
2.14.1 with CUDA 13.0, Python 3.13), and [`notebooks/A-Mark_v2_training.ipynb`](notebooks/A-Mark_v2_training.ipynb)
is its English version. The notebook copies the code and audio from Drive, checks the 1,930 clips against the
SHA-256 values in the provenance files, trains the five teachers, and then trains and evaluates the student with
the new teacher weights. The seed sets the validation splits, the initial weights and the batch order of the
teachers and the student.

Mean ± sample standard deviation over the five runs:

| Task | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| Six classes | 0.7043 ± 0.0147 | 0.7446 ± 0.0151 | 0.7043 ± 0.0147 | 0.7052 ± 0.0186 |
| Inter-floor noise (five classes) vs `others` | 0.8280 ± 0.0197 | 0.9364 ± 0.0087 | 0.8516 ± 0.0261 | 0.8918 ± 0.0137 |

Results of each run:

| Seed | Six classes (Acc / Macro P / Macro R / Macro F1) | Binary (Acc / P / R / F1) |
|---|---|---|
| 42 | 0.7217 / 0.7606 / 0.7217 / 0.7192 | 0.8617 / 0.9371 / 0.8940 / 0.9150 |
| 1 | 0.7033 / 0.7283 / 0.7033 / 0.7053 | 0.8283 / 0.9306 / 0.8580 / 0.8928 |
| 2 | 0.7033 / 0.7316 / 0.7033 / 0.7105 | 0.8117 / 0.9253 / 0.8420 / 0.8817 |
| 3 | 0.6817 / 0.7432 / 0.6817 / 0.6735 | 0.8183 / 0.9474 / 0.8280 / 0.8837 |
| 4 | 0.7117 / 0.7593 / 0.7117 / 0.7175 | 0.8200 / 0.9414 / 0.8360 / 0.8856 |

Mean confusion matrix over the five runs (rows are the true class, 100 segments each):

| | thumping | water | drill | hammer | voice | others |
|---|---|---|---|---|---|---|
| thumping | 58.2 | 2.2 | 0.8 | 13.8 | 0.2 | 24.8 |
| water | 0.0 | 62.4 | 5.2 | 0.0 | 2.2 | 30.2 |
| drill | 0.0 | 32.6 | 51.6 | 4.2 | 3.2 | 8.4 |
| hammer | 6.6 | 0.0 | 0.0 | 90.0 | 0.0 | 3.4 |
| voice | 0.0 | 0.4 | 2.8 | 0.0 | 89.4 | 7.4 |
| others | 1.6 | 13.0 | 6.2 | 1.0 | 7.2 | 71.0 |

The result file of each run in [`results/v2/`](results/v2/) records the confusion matrix, the metrics, the runtime
and the SHA-256 of the teacher weights, the student weights and the index files. `amark_v2_summary.json` contains
the statistics above, and the weights of the five runs are in the release described under Weights.

Compared with the paper weights, the v2 runs give 0.57 percentage points lower accuracy, 4.50 points lower macro
precision, 0.57 points lower macro recall and 1.23 points higher macro F1 on the six-class task. On the binary task
accuracy, precision, recall and F1 change by −3.53, −4.96, +0.36 and −2.00 points, respectively. Binary precision
falls because the v2 student labels more `others` segments as inter-floor noise, 29 of 100 against 6 for the paper
weights.

### Remaining errors

The mean confusion matrix shows the two error patterns that the paper reports. Hammer and thumping are confused in
both directions, and inter-floor noise is often labeled `others`, especially thumping and water. Voice, which the
paper reports as often confused with `others`, is the second best recognized class in v2, where its clips come from
CHiME-6 adult conversation. A new pattern in v2 is that drill segments are often predicted as water.

We attribute these errors to how the teachers are built and combined. Each teacher is a small CNN trained from
scratch on 250 clips, with one-second segments as input. The teacher scores are combined by a fixed rule, so when a
teacher also responds to another class, its error carries over to the student.

### Changes in KAMPA

[KAMPA](https://github.com/KAMPA-audio/KAMPA), the follow-up to A-Mark, keeps fixed binary teachers and a single
student but uses different teachers and a different way of combining their scores. Its eight teachers are
EfficientAT mn10 models pre-trained on AudioSet, and they take the whole 3-second clip as input. A meta-classifier
fitted on the labeled clips combines the eight teacher scores into a nine-class distribution that includes
`others`, so the weight of each teacher is learned from labeled data. Each selected unlabeled clip then receives
one pseudo-label or two candidate labels with a confidence weight. KAMPA also splits water into `water_toilet` and
`water_shower`. With 200 labeled clips, KAMPA reaches 0.9316 ± 0.0102 accuracy, 0.9341 ± 0.0096 macro precision,
0.9316 ± 0.0102 macro recall and 0.9314 ± 0.0098 macro F1 over seeds 1 to 5 on its nine-class test set of 430
clips.

## Data

The repository contains no audio, because most clips come from AI Hub, whose terms do not allow redistribution. The
three student folders contain the following clips:

| Folder | v1 (paper) | v2 (retraining) |
|---|---|---|
| `data_source_labeled/<class>/` | 57 clips | 60 clips, 10 per class |
| `data_source_test/<class>/` | 120 clips | 120 clips, 20 per class |
| `data_source_unlabeled/` | 500 clips | 500 clips, 83 or 84 per class, numbered in random order |

[`data/provenance_v1.csv`](data/provenance_v1.csv) lists the v1 files. We matched 102 of them byte for byte to
AI Hub dataset 71296 and marked the rest `unknown`. Tracing the files showed two problems in v1. The labeled
`drill_sound` folder contains 7 clips, while the paper reports 10 per class (`construction_drill_2`, `_4` and `_5` are
missing from the first commit on). The drill teacher's data (mark2.7.0, files 31 to 50) contains the 20
`drill_sound` test clips.

We collected v2 at the same scale and assigned each recording to only one of the teacher data, the student's
labeled data, its unlabeled data and its test data. A recording here means one AI Hub recording day (the date in the
file name), one Freesound uploader, one BBC disc (the first five digits of the ID) or one CHiME-6 session.
[`data/provenance_v2.csv`](data/provenance_v2.csv) lists the v2 files with the source, the source file or ID, the
start time of the 15-second cut, the licence and the SHA-256 of each clip. The v2 clips come from the following
sources:

| Class | v2 sources |
|---|---|
| `thumping` | AI Hub 71296 adult and child footsteps, half each |
| `water_sound` | AI Hub 71296 toilet flush and shower, half each |
| `drill_sound` | AI Hub 71296 rock drill, FSD50K `Drill` clips of 15 s or longer, BBC Sound Effects electric and hand drills |
| `hammer_sound` | AI Hub 71296 hammering |
| `human_voice` | CHiME-6 adult conversation (Kinect array CH1), sessions S02 for the teachers, S21 for labeled clips, S09 for unlabeled clips and S01 for test clips |
| `others` | Half indoor household sounds (FSD50K cooking, eating and working clips) and half outdoor sounds (AI Hub 71296 traffic and loudspeaker) |

[reproducibility/v2_data](reproducibility/v2_data/) describes how we chose the sources, checked and cut the clips,
and built the clip lists.

## Weights

[Release v1.0.0](https://github.com/HSHKD-A-Mark/A-Mark/releases/tag/v1.0.0) contains six archives, each holding a
student and the ten teacher files it was trained with.

| Archive | Content |
|---|---|
| `A-Mark_v1_paper.zip` | Weights used for the paper and the v1 results above |
| `A-Mark_v2_seed<n>.zip` (n = 42, 1, 2, 3, 4) | Weights of the five v2 runs |

`SHA256SUMS.txt` lists the SHA-256 of each archive and of each file in it. To evaluate a run, unzip its archive
into this folder, prepare `data_test/` and `dataset_test.csv` with steps 4 and 5 of `run_all.py`, and run
`python eval.py --mark_version mark3.2.0`.

## Training and evaluation

To train the student, copy the ten `best_teacher_{encoder,classifier}_mark2.{5..9}.0.pth` files from the teacher
runs into this folder, put the audio into the three `data_source_*` folders and run

```bash
python run_all.py --mark_version mark3.2.0 --seed 42
```

`run_all.py` resamples every clip to 16 kHz and 15 s, builds the index files, trains the student and evaluates it on
the test set. Its `--seed` option (default 42) sets the seed of the student, and `teacher_train.py` takes the same
option. For each seed, the notebook trains the teachers, trains the student and evaluates it, and it skips seeds whose
results are already on Drive.

The loss follows Eq. (1) of the paper, with fixed weights of 0.7 for the soft term and 0.3 for the hard term and a
temperature of 4. Cross-entropy applies to the labeled segments and the KL term to all segments. During training the
student keeps the weights with the lowest validation loss and stops after ten epochs without improvement. Its
validation set is 10% of the labeled segments, split at segment level.

We adapted the code of the first commit to the recollected v2 data. The model of the paper, which consists of the
encoder, the text-embedding head, the five teachers and the loss of Eq. (1), is unchanged. We made the following
changes.

1. We fixed two errors that stopped the pipeline. Step 5 of `run_all.py` called a missing script and now calls
   `generate_dataset_index_mark3.py --mode test`. The student's text embeddings included the parser's seventh class
   `dummy_label` and now come from the six classes of `get_classes_for_evaluation()`.
2. As the paper describes, the KL term now covers labeled and unlabeled segments and the student uses early
   stopping. The first commit applied the KL term to unlabeled segments only and saved the weights after 80 epochs.
3. The ensemble builds the prompts of each teacher from the class names that teacher was trained with (`water`,
   `construction`, `daily_human`). The first commit used the student's names (`water_sound`, `drill_sound`,
   `hammer_sound`, `human_voice`).
4. The ensemble treats the teachers as independent experts and multiplies their probabilities. P(class k) is
   proportional to the probability that teacher k gives its class times the probabilities of `others` from the
   other teachers, and P(`others`) is proportional to the product of all five `others` probabilities. After division
   by the common factor, the score of class k is the log-odds of teacher k and the score of `others` is 0. The first
   commit used the mean of the five `others` logits, which put `others` first unless one teacher was very
   confident. The paper describes the soft label as an aggregation of the per-class scores and the `others` score.
5. Teachers and student stop after ten epochs without improvement, the value that `student_train_distillation.py`
   in the teacher repository uses. The first commit stopped the teachers after two epochs without improvement. In
   the first v2 run the teachers then stopped after 4 to 7 epochs and the student labeled most test segments
   `others`, so we raised the patience to ten.

## License

The code is released under the PolyForm Noncommercial License 1.0.0 ([LICENSE](LICENSE)).
