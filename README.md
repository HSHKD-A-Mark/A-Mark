# HSHKD A-Mark (Mark3.2.0)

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

Evaluated with the stored weights `student_model_mark3.2.0.pth` on the v1 test set: 120 clips, scored as 600
one-second segments (five per clip). The confusion matrix matches Figure 5 of the paper cell for cell.

| Task | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| Six classes | 0.7100 | 0.7896 | 0.7100 | 0.6929 |
| Inter-floor noise (five classes) vs `others` | 0.8633 | 0.9860 | 0.8480 | 0.9118 |

For the binary task the precision, recall and F1 are those of the inter-floor noise class (TP 424, FN 76, FP 6,
TN 94). Results of the v2 retraining will be added after the run.

## Data

Audio is not in this repository; most of it comes from AI Hub, whose terms do not allow redistribution.

| Folder | v1 (paper) | v2 (retraining) |
|---|---|---|
| `data_source_labeled/<class>/` | 57 clips | 60 clips, 10 per class |
| `data_source_test/<class>/` | 120 clips | 120 clips, 20 per class |
| `data_source_unlabeled/` | 500 clips | 500 clips, 83 or 84 per class, numbered in random order |

- [`data/provenance_v1.csv`](data/provenance_v1.csv): the v1 files. 102 of 677 were matched byte for byte to AI Hub
  dataset 71296; the others are marked `unknown`. Two problems of v1 were found while tracing it. The labeled
  `drill_sound` folder holds 7 clips instead of 10 (`construction_drill_2`, `_4` and `_5` are missing from the first
  commit on), while the paper states 10 per class. And the drill teacher's data (mark2.7.0, files 31 to 50) contains
  the 20 `drill_sound` test clips, so for that class the test set was not independent of the teachers.
- [`data/provenance_v2.csv`](data/provenance_v2.csv): the v2 files, with source, source file or ID, start time of
  the 15-second cut, licence and SHA-256 of each clip.

v2 was collected again at the same scale. No recording appears in more than one of teacher data, student labeled
data, student unlabeled data and student test data. A recording is one AI Hub recording day (the date in the file
name), one Freesound uploader, one BBC disc (first five digits of the ID) or one CHiME-6 session.

| Class | v2 sources |
|---|---|
| `thumping` | AI Hub 71296 adult and child footsteps, half each |
| `water_sound` | AI Hub 71296 toilet flush and shower, half each |
| `drill_sound` | AI Hub 71296 rock drill, FSD50K `Drill` clips of 15 s or longer, BBC Sound Effects electric and hand drills |
| `hammer_sound` | AI Hub 71296 hammering |
| `human_voice` | CHiME-6 adult conversation (Kinect array CH1); teachers S02, labeled S21, unlabeled S09, test S01 |
| `others` | half indoor household sounds (FSD50K cooking, eating and working clips), half outdoor sounds (AI Hub 71296 traffic and loudspeaker) |

Every clip passed the waveform checks used for KAMPA (level, peak and clipping) on the whole clip and on its first
five seconds, which are the part the teachers see. Two unlabeled drill clips have a silent stretch longer than three
seconds and are marked `WARN`. Clips longer than 15 s were cut at the window whose first five seconds are loudest.
How the sources were chosen and how to rebuild the clip list is described in
[reproducibility/v2_data](reproducibility/v2_data/).

## Training and evaluation

Copy the ten `best_teacher_{encoder,classifier}_mark2.{5..9}.0.pth` files from the teacher runs into this folder,
place the audio in the three `data_source_*` folders and run

```bash
python run_all.py --mark_version mark3.2.0
```

`run_all.py` resamples every clip to 16 kHz and 15 s, builds the index files, trains the student and evaluates it on
the test set.

The loss follows Eq. (1) of the paper with fixed weights (soft 0.7, hard 0.3) and temperature 4: cross-entropy on
labeled segments and the KL term on all segments, labeled and unlabeled. The student keeps the weights with the
lowest validation loss and stops after ten epochs without improvement, as the teachers do. Its validation set is
10% of the labeled segments, split at segment level like the teachers' validation set.

Changes to the code of the first commit, made while retraining on the recollected v2 data. The model itself is
unchanged: the same encoder and text-embedding head, the same five teachers and the loss of Eq. (1).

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
  the score of `others`. With the final v2 teachers, the top target matches the true class on 79% of the unlabeled
  segments, against 25% with the old rule (which put `others` on top for 90% of them). The paper describes the soft
  label only as an aggregation of the per-class and "other" scores.
- Early stopping waited two epochs in the teachers' `teacher_train.py` (in
  [A-Mark-binary-teachers](https://github.com/HSHKD-A-Mark/A-Mark-binary-teachers), `B_T_<n>/teacher_train.py`). In
  the first v2 run the teachers stopped after 4 to 7 epochs and the student labeled most test segments `others`.
  Teachers and student now wait ten epochs, the value that `student_train_distillation.py` in the teacher repository
  already uses. The paper gives no patience value. This change was made after looking at that first run.

## License

PolyForm Noncommercial License 1.0.0. See [LICENSE](LICENSE).
