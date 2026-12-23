# Rebuilding the v2 data

English | [한국어](README.ko.md)

These scripts produced the v2 clip lists in `data/provenance_v2.csv` (student) and `B_T_<n>/data/provenance_v2.csv`
(teachers), and the v1 lists in `provenance_v1.csv`. We ran them once on a local machine, so each script sets its
input and output folders in constants at the top, which need to be changed before running. The comments in the
scripts are in Korean.

## Sources to download

| Source | What is used | Where to get it |
|---|---|---|
| AI Hub 71296 | Footsteps, hammering, toilet flush, shower, rock drill, traffic, loudspeaker | Apply at aihub.or.kr (dataset 71296). The terms do not allow redistribution |
| CHiME-6 | Kinect array CH1 of dev S02, S09 and eval S01, S21, with transcriptions | OpenSLR 150 |
| FSD50K | `Drill` clips and household clips of 15 s or longer | Zenodo 4060432 |
| BBC Sound Effects | The 16 drill recordings listed in `lists/bbc_drill_ids.csv` | sound-effects.bbcrewind.co.uk (RemArc licence, which does not allow redistribution) |

## Order

1. `index_aihub.py` computes a fingerprint of each AI Hub 71296 file, the MD5 of 8 KB at offset 300,000 together with
   the file size.
2. `cut_chime6_voice.py` joins overlapping utterances in the CHiME-6 transcriptions, takes one 15 s clip from each
   speech region of 15.2 s or longer while rotating over the Kinect arrays, and writes
   `lists/chime6_voice_candidates.csv`.
3. `drill_durations.py` and `fetch_drill.py` collect the FSD50K `Drill` clips and their metadata in
   `lists/drill_fetched.csv`. `home_candidates.py` and `fetch_home.py` collect FSD50K household clips of 15 s or
   longer that carry a cooking, eating or working label and no label from the excluded set (speech, water, footsteps,
   tools, doors, animals and others). They pick 140 clips, rotating over uploaders with seed 42, and write
   `lists/home_fetched.csv`. The label sets come from `gate_external_candidates.py` in KAMPA.
4. `build_manifest.py` assigns the recordings to the four splits, picks the clips by the rules below and writes
   `manifest_v2.csv`.
5. `materialize.py` writes the clips in the folder layout of the two repositories, together with `provenance_v2.csv`.
6. `make_provenance_v2.py` splits `provenance_v2.csv` by repository.

`index_amark.py`, `confirm_blob.py` and `make_provenance_v1.py` trace the v1 files back to AI Hub. They find
candidates by fingerprint and confirm each match by comparing the git blob SHA-1 of the whole file.

## Rules in `build_manifest.py`

1. The four splits are the teachers (T), the student's labeled data (L), its unlabeled data (U) and its test data
   (E), and each recording goes to one split. A recording is one AI Hub recording day from the file name, one
   Freesound uploader, one BBC disc (the first five digits of the ID) or one CHiME-6 session.
2. Recordings are assigned, largest first, to the split whose share of each class is furthest below its target
   (seed 42). The CHiME-6 sessions are fixed, S02 for T, S21 for L, S09 for U and S01 for E.
3. Each class gets 50 clips for the teachers (100 `others`, half indoor and half outdoor), 10 labeled clips and 20 test
   clips, and the unlabeled data has 500 clips (83 or 84 per class).
4. Within a split, clips are taken in turn from each subclass and, inside a subclass, from each recording.
5. `check_waveform` from `validate_dataset.py` in KAMPA checks the level, the peak and clipping on the whole 15 s and
   on the first 5 s. A silent run (|x| < 0.01) of 3 s or more marks a clip `WARN`, and `WARN` clips are used only when
   a split runs short.
6. For a clip longer than 15 s, the script takes the 15 s window whose first 5 s has the highest RMS (0.5 s steps),
   and the windows taken from one recording do not overlap. AI Hub files are already 15 s long and are copied as they
   are.
