# HSHKD A-Mark (Mark3.2.0)

English | [한국어](README.ko.md)

A-Mark classifies 15-second residential audio clips into five inter-floor noise types and `others`. A single student
model learns from a few labeled clips with cross-entropy and from labeled and unlabeled clips with the soft targets
of five binary teachers (hard-soft hybrid knowledge distillation). The teachers are in
[A-Mark-binary-teachers](https://github.com/HSHKD-A-Mark/A-Mark-binary-teachers).

Su Jin Ahn, Young Min Jeon, Jea Pil Ko, Ji Su Park. HSHKD A-Mark: An Audio Classification Model with Hard-Soft
Hybrid Knowledge Distillation. In Proceedings of CSA 2025, Lecture Notes in Electrical Engineering, vol. 1583,
Springer Singapore, 2026. https://doi.org/10.1007/978-981-95-7896-2_41 (oral presentation, manuscript ID 0051)

## Classes

`thumping`, `water_sound`, `drill_sound`, `hammer_sound`, `human_voice`, `others`. The class of a labeled or test
clip is the name of the folder it sits in.

## Results of the paper weights (v1)

We evaluated the stored weights `student_model_mark3.2.0.pth` on the v1 test set: 120 clips, scored as 600
one-second segments (five per clip). The confusion matrix matches Figure 5 of the paper cell for cell.

| Task | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| Six classes | 0.7100 | 0.7896 | 0.7100 | 0.6929 |
| Inter-floor noise (five classes) vs `others` | 0.8633 | 0.9860 | 0.8480 | 0.9118 |

For the binary task the precision, recall and F1 are those of the inter-floor noise class (TP 424, FN 76, FP 6,
TN 94).

## Results of the v2 retraining

We ran [`notebooks/A-Mark_v2_학습.ipynb`](notebooks/A-Mark_v2_학습.ipynb) five times on Google Colab (Tesla T4,
driver 580.82.07, PyTorch 2.14.1 with CUDA 13.0, Python 3.13), once for each of the seeds 42, 1, 2, 3 and 4. Every
run starts from scratch. The notebook copies the code and audio from Drive and checks all 1,930 clips against the
SHA-256 values in the provenance files. It then trains the five teachers, trains the student with the new teacher
weights and evaluates the student on the test set (120 clips, 600 segments). The seed fixes the teachers' and the
student's validation splits, the initial weights and the batch order. cuDNN runs in its default non-deterministic
mode, so repeating a seed on the same GPU can give slightly different numbers.

Mean ± sample standard deviation over the five runs:

| Task | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| Six classes | 0.7043 ± 0.0147 | 0.7446 ± 0.0151 | 0.7043 ± 0.0147 | 0.7052 ± 0.0186 |
| Inter-floor noise (five classes) vs `others` | 0.8280 ± 0.0197 | 0.9364 ± 0.0087 | 0.8516 ± 0.0261 | 0.8918 ± 0.0137 |

| Seed | Six classes (Acc / Macro P / Macro R / Macro F1) | Binary (Acc / P / R / F1) | Teacher epochs, B_T_1 to B_T_5 | Student epochs |
|---|---|---|---|---|
| 42 | 0.7217 / 0.7606 / 0.7217 / 0.7192 | 0.8617 / 0.9371 / 0.8940 / 0.9150 | 76, 80, 77, 47, 36 | 27 |
| 1 | 0.7033 / 0.7283 / 0.7033 / 0.7053 | 0.8283 / 0.9306 / 0.8580 / 0.8928 | 31, 78, 80, 57, 31 | 27 |
| 2 | 0.7033 / 0.7316 / 0.7033 / 0.7105 | 0.8117 / 0.9253 / 0.8420 / 0.8817 | 80, 60, 48, 43, 34 | 35 |
| 3 | 0.6817 / 0.7432 / 0.6817 / 0.6735 | 0.8183 / 0.9474 / 0.8280 / 0.8837 | 60, 59, 36, 52, 32 | 24 |
| 4 | 0.7117 / 0.7593 / 0.7117 / 0.7175 | 0.8200 / 0.9414 / 0.8360 / 0.8856 | 67, 30, 73, 80, 32 | 45 |

Mean confusion matrix over the five runs (rows are the true class, 100 segments each):

| | thumping | water | drill | hammer | voice | others |
|---|---|---|---|---|---|---|
| thumping | **58.2** | 2.2 | 0.8 | 13.8 | 0.2 | 24.8 |
| water | 0.0 | **62.4** | 5.2 | 0.0 | 2.2 | 30.2 |
| drill | 0.0 | 32.6 | **51.6** | 4.2 | 3.2 | 8.4 |
| hammer | 6.6 | 0.0 | 0.0 | **90.0** | 0.0 | 3.4 |
| voice | 0.0 | 0.4 | 2.8 | 0.0 | **89.4** | 7.4 |
| others | 1.6 | 13.0 | 6.2 | 1.0 | 7.2 | **71.0** |

[`results/v2/`](results/v2/) holds one file per seed (confusion matrix, metrics, runtime, and the SHA-256 of the
teacher weights, the student weights and the index files) and `amark_v2_summary.json` with the statistics above.
The weights of all five runs are in the release (see Weights).

Against the paper weights, the six-class macro F1 is higher (0.7052 against 0.6929) and the accuracy is 0.006 lower.
Binary recall is higher (0.8516 against 0.8480), but binary precision falls from 0.9860 to 0.9364. On average the
v2 student labels 29 of the 100 `others` segments as inter-floor noise, where the paper weights label 6. The v1
numbers come from a single run on a test set whose drill clips were also in the drill teacher's data (see Data).
In v2 the teachers, the student's training data and the test set come from different recordings.

### Errors that remain

Two error patterns reported in the paper are still present in v2. Hammer and thumping are confused in both
directions (per run, 13.8 thumping segments go to hammer and 6.6 hammer segments to thumping), and inter-floor noise
is missed as `others` (24.8 thumping and 30.2 water segments). Voice, which the paper reports as often confused with
`others`, reaches 89.4 correct segments out of 100. Its v2 clips come from CHiME-6 adult conversation. Drill is often
predicted as water (32.6 segments), an error that the paper did not report.

These errors come from the teachers and from the way their scores are combined. Each teacher is a small CNN trained
from scratch on 250 clips and sees one-second segments, and the student receives the teachers' opinions through a
fixed rule. A teacher that also reacts to another class passes that mistake on to the student. In our checks the
water teacher gave drill clips high scores.

### How KAMPA changes this

[KAMPA](https://github.com/KAMPA-audio/KAMPA), the follow-up to A-Mark, keeps fixed binary teachers and a single
student and changes the parts these errors point to:

- Teachers: eight EfficientAT mn10 teachers pre-trained on AudioSet, each given a whole 3-second clip, in place of
  small CNNs trained from scratch on one-second segments.
- Combining the teachers: a meta-classifier fitted on the same labeled clips as the student turns the eight teacher
  scores into a nine-class distribution that includes `others`. The weight of each teacher's score is learned from
  the labeled data.
- Uncertain clips: each selected unlabeled clip gets one pseudo-label or two candidate labels, weighted by
  confidence.
- Classes: water is split into `water_toilet` and `water_shower`.

With 200 labeled clips KAMPA reaches 0.9316 ± 0.0102 accuracy and 0.9314 ± 0.0098 macro F1 over seeds 1 to 5, on
its own nine-class test set of 430 clips.

## Data

The repository contains no audio. Most clips come from AI Hub, whose terms do not allow redistribution.

| Folder | v1 (paper) | v2 (retraining) |
|---|---|---|
| `data_source_labeled/<class>/` | 57 clips | 60 clips, 10 per class |
| `data_source_test/<class>/` | 120 clips | 120 clips, 20 per class |
| `data_source_unlabeled/` | 500 clips | 500 clips, 83 or 84 per class, numbered in random order |

- [`data/provenance_v1.csv`](data/provenance_v1.csv): the v1 files. We matched 102 of 677 byte for byte to AI Hub
  dataset 71296 and marked the others `unknown`. Tracing v1 brought up two problems. The labeled `drill_sound`
  folder holds 7 clips instead of the 10 per class stated in the paper (`construction_drill_2`, `_4` and `_5` are
  missing from the first commit on). The drill teacher's data (mark2.7.0, files 31 to 50) also contains the 20
  `drill_sound` test clips, so for that class the v1 test set shares clips with the teachers.
- [`data/provenance_v2.csv`](data/provenance_v2.csv): the v2 files, with source, source file or ID, start time of
  the 15-second cut, licence and SHA-256 of each clip.

We collected v2 again at the same scale. Each recording appears in only one of teacher data, student labeled data,
student unlabeled data and student test data. A recording is one AI Hub recording day (the date in the file name),
one Freesound uploader, one BBC disc (first five digits of the ID) or one CHiME-6 session.

| Class | v2 sources |
|---|---|
| `thumping` | AI Hub 71296 adult and child footsteps, half each |
| `water_sound` | AI Hub 71296 toilet flush and shower, half each |
| `drill_sound` | AI Hub 71296 rock drill, FSD50K `Drill` clips of 15 s or longer, BBC Sound Effects electric and hand drills |
| `hammer_sound` | AI Hub 71296 hammering |
| `human_voice` | CHiME-6 adult conversation (Kinect array CH1): teachers S02, labeled S21, unlabeled S09, test S01 |
| `others` | half indoor household sounds (FSD50K cooking, eating and working clips), half outdoor sounds (AI Hub 71296 traffic and loudspeaker) |

Every clip passed the waveform checks used for KAMPA (level, peak and clipping) on the whole clip and on its first
five seconds, which are the part the teachers see. Two unlabeled drill clips have a silent stretch longer than three
seconds and are marked `WARN`. Clips longer than 15 s were cut at the window whose first five seconds are loudest.
[reproducibility/v2_data](reproducibility/v2_data/) describes how the sources were chosen and how to rebuild the
clip list.

## Weights

[Release v1.0.0](https://github.com/HSHKD-A-Mark/A-Mark/releases/tag/v1.0.0) contains six archives, each with the
student and the ten teacher files it was trained with:

| Archive | Content |
|---|---|
| `A-Mark_v1_paper.zip` | The weights behind the paper and the v1 results above |
| `A-Mark_v2_seed<n>.zip` (n = 42, 1, 2, 3, 4) | The five v2 runs |

`SHA256SUMS.txt` lists the SHA-256 of every archive and of every file inside it. The v2 values also appear in
`results/v2/amark_v2_seed<n>.json`. To evaluate a run, unzip its archive into this folder and run
`python eval.py --mark_version mark3.2.0` after preparing `data_test/` and `dataset_test.csv` (steps 4 and 5 of
`run_all.py`).

## Training and evaluation

Copy the ten `best_teacher_{encoder,classifier}_mark2.{5..9}.0.pth` files from the teacher runs into this folder,
place the audio in the three `data_source_*` folders and run

```bash
python run_all.py --mark_version mark3.2.0 --seed 42
```

`run_all.py` resamples every clip to 16 kHz and 15 s, builds the index files, trains the student and evaluates it on
the test set. `--seed` (default 42) sets the student's seed, and the teachers take the same option. The notebook
runs the whole chain, teachers included, once per seed and skips seeds whose result is already on Drive.

The loss follows Eq. (1) of the paper with fixed weights (soft 0.7, hard 0.3) and temperature 4: cross-entropy on
labeled segments and the KL term on all segments, labeled and unlabeled. The student keeps the weights with the
lowest validation loss and stops after ten epochs without improvement, as the teachers do. Its validation set is
10% of the labeled segments, split at segment level like the teachers' validation set.

We changed the code of the first commit while retraining on the recollected v2 data. The model itself is unchanged:
the same encoder and text-embedding head, the same five teachers and the loss of Eq. (1).

- Step 5 of `run_all.py` called a file that does not exist (`generate_test_index_mark3.py`). It now calls
  `generate_dataset_index_mark3.py --mode test`, the script that builds the test index.
- `vild_config.py` lists a seventh class, `dummy_label`, so that the parser accepts unlabeled clips.
  `train_mark3_2_0.py` built the student's text embeddings from all seven names while the teacher ensemble
  produces six-class targets, and training stopped at the first KL term with a size mismatch (7 vs 6). The
  student's text embeddings now come from `get_classes_for_evaluation()`, the six classes that the ensemble and
  `eval.py` already use.
- The KL term was computed on unlabeled segments only, and the student was trained for 80 epochs with the last
  weights saved. Both now follow the paper as described above.
- The ensemble built each teacher's prompts from the student's class names (`water_sound`, `drill_sound`,
  `hammer_sound`, `human_voice`), but the teachers were trained with `water`, `construction` and `daily_human`.
  It now uses the names each teacher was trained with.
- The ensemble's `others` score was the mean of the five teachers' `others` logits, while each class score came from
  one teacher. Unless that teacher was very confident, `others` won. The ensemble now treats the teachers as
  independent experts and multiplies their probabilities: P(class k) is proportional to teacher k's probability of
  its class times the other teachers' probabilities of `others`, and P(`others`) to the product of all five
  `others` probabilities. Dividing by the common factor leaves teacher k's log-odds as the score of class k and 0 as
  the score of `others`. With teachers trained with the final settings (one local CPU run), the top target matches
  the true class on 79% of the unlabeled segments, against 25% with the old rule, which put `others` on top for 90%
  of them. The paper describes the soft label as an aggregation of the per-class and "other" scores.
- Early stopping waited two epochs in the teachers' `teacher_train.py` (in
  [A-Mark-binary-teachers](https://github.com/HSHKD-A-Mark/A-Mark-binary-teachers), `B_T_<n>/teacher_train.py`). In
  the first v2 run the teachers stopped after 4 to 7 epochs and the student labeled most test segments `others`.
  After that run we raised the patience of the teachers and the student to ten epochs, the value that
  `student_train_distillation.py` in the teacher repository already uses. The paper leaves the patience open.

## License

PolyForm Noncommercial License 1.0.0. See [LICENSE](LICENSE).
