# Rebuilding the v2 data

These scripts produced the v2 clip lists in `data/provenance_v2.csv` (student) and `B_T_<n>/data/provenance_v2.csv`
(teachers), and the v1 lists in `provenance_v1.csv`. They were run once on a local machine, so each script names its
input and output folders in constants at the top; change them before running. Comments in the scripts are in Korean.

## Sources to download

| Source | What is used | Where to get it |
|---|---|---|
| AI Hub 71296 | footsteps, hammering, toilet flush, shower, rock drill, traffic, loudspeaker | Apply at aihub.or.kr (dataset 71296). Not redistributable. |
| CHiME-6 | Kinect array CH1 of dev S02, S09 and eval S01, S21, with transcriptions | OpenSLR 150 |
| FSD50K | `Drill` clips and household clips of 15 s or longer | Zenodo 4060432 |
| BBC Sound Effects | 16 drill recordings listed in `lists/bbc_drill_ids.csv` | sound-effects.bbcrewind.co.uk (RemArc licence, not redistributable) |

## Order

1. `index_aihub.py`: fingerprint of every AI Hub 71296 file (MD5 of 8 KB at offset 300,000, plus size).
2. `cut_chime6_voice.py`: from the CHiME-6 transcriptions, joins overlapping utterances and takes one 15 s clip from
   every speech region of 15.2 s or longer, rotating over the Kinect arrays → `lists/chime6_voice_candidates.csv`.
3. `drill_durations.py`, `fetch_drill.py`: FSD50K `Drill` clips and their metadata → `lists/drill_fetched.csv`.
   `home_candidates.py`, `fetch_home.py`: FSD50K household clips that carry a cooking, eating or working label and
   none of the excluded labels (speech, water, footsteps, tools, doors, animals and others), 15 s or longer; 140 picked,
   rotating over uploaders with seed 42 → `lists/home_fetched.csv`. The label sets are read from KAMPA's
   `gate_external_candidates.py`.
4. `build_manifest.py`: assigns recordings to the four splits and picks the clips (see below) → `manifest_v2.csv`.
5. `materialize.py`: writes the clips in the folder layout of the two repositories and `provenance_v2.csv`.
6. `make_provenance_v2.py`: splits `provenance_v2.csv` by repository.

`index_amark.py`, `confirm_blob.py` and `make_provenance_v1.py` trace the v1 files back to AI Hub: candidates are
found by fingerprint and confirmed by comparing the git blob SHA-1 of the whole file.

## Rules in `build_manifest.py`

- Splits: teachers (T), student labeled (L), student unlabeled (U), student test (E). A recording goes to one split
  only. Recording units: AI Hub recording day from the file name, Freesound uploader, BBC disc (first five digits of
  the ID), CHiME-6 session.
- Recordings are assigned, largest first, to the split whose share of each class is furthest below its target
  (seed 42). CHiME-6 sessions are fixed: T S02, L S21, U S09, E S01.
- Counts: 50 per class for the teachers (100 `others`, half indoor and half outdoor), 10 labeled and 20 test per
  class, 500 unlabeled (83 or 84 per class).
- Within a split, clips are taken in turn from each subclass and, inside a subclass, from each recording.
- Quality: `check_waveform` from KAMPA's `validate_dataset.py` (level, peak, clipping) on the whole 15 s and on the
  first 5 s; a silent run (|x| < 0.01) of 3 s or more marks a clip `WARN`. `WARN` clips are used only when a split
  runs short.
- Clips longer than 15 s: the 15 s window whose first 5 s has the highest RMS (0.5 s steps); several windows from one
  recording do not overlap. AI Hub files are already 15 s and are copied unchanged.
