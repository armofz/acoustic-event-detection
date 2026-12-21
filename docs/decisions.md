# Classes (13.10.26)

Five classes from ESC-50 and FSD50K: **alarm** (generic alarm), **phone** (ringtone or phone alarm), **door_knock_bell** (knock or doorbell), **glass_breaking** and **siren** (emergency services). Dataset v2 removes phone and adds more classes (see Dataset v2).

| Reason | Description | Solution |
| --- | --- | --- |
| Voice sounds | Crying, coughing and laughing are voice sounds, and v1 only detects other sounds | Leave them out (v2 adds them back) |
| Parent labels in FSD50K | A clip also has the labels of its parent classes: Doorbell and Siren also have Alarm | Check the specific labels first; use Alarm only when none of them is present |
| No emergency alarm | No dataset has a smoke or fire alarm label | alarm is a generic alarm; emergency alarms are left for later |
| Noisy Alarm label | In listening tests most clips were not clean alarms | Rank clips by the FSD50K quality ratings and drop silent clips |
| Shared recordings | Some ESC-50 and FSD50K clips come from the same Freesound recording | Keep one copy |
| Official split too small | The FSD50K validation set has too few clips of these classes | Own split: 70/15/15, balanced by class |
| Data leakage | FSD50K never puts one uploader in both dev and eval | Keep all clips of an uploader in the same split |
| Unbalanced classes | Some classes have many more clips | At most 160 clips per class |


# Dataset v1 (22.10.26)

800 clips, 160 per class (door_knock_bell: 80 knock and 80 doorbell), split 70/15/15 (112/24/24 per class). List: `data/splits/manifest_v1.csv`, made by `src/build_dataset_v1.py`.

| Reason | Description | Solution |
| --- | --- | --- |
| Duplicate recordings | 94 FSD50K clips come from the same recording as an ESC-50 clip | Keep the ESC-50 clip |
| Silent clips | 4 clips were silent (3 alarm, 1 siren) | Drop clips with a peak below 1 % of full scale and take the next one |
| Mixed alarm class | Only 5 of 8 alarm clips heard were typical alarms; many FSD50K Alarm clips are sound effects | Keep the class in v1, change it later |

## Spectrograms (25.10.26)

Each clip gives one log-Mel of its 2 loudest seconds (64 bands x 201 frames), with the PANNs Cnn14 settings: 32 kHz, window of 1024, hop of 320, 64 bands from 50 Hz to 14 kHz.

### Window length (26.10.26)

Three log-Mel versions with windows of 512, 1024 (PANNs) and 2048 samples (16, 32 and 64 ms), from `src/make_logmel.py --n-fft`. Hop, bands, frequency range and segment stay the same, so only the window changes.

### Representations and models (31.10.26)

`src/make_cqt.py` makes a CQT to compare with the log-Mel: 64 bins, 8 per octave from 50 Hz, same hop and segment, so the size is the same (64 x 201). It reaches 11.7 kHz; with the usual 12 bins per octave it would stop at 1.9 kHz.

Each model is trained with seeds 1, 2 and 3 and compared by the mean macro F1 on validation (120 clips). One seed is not enough: the CNN got 0.751 with seed 666 but 0.664 to 0.728 with seeds 1 to 3. Test is kept for the final evaluation.

| Model | Input | Seed 1 | Seed 2 | Seed 3 | Mean |
| --- | --- | --- | --- | --- | --- |
| CNN from scratch | log-Mel, window 512 | 0.713 | 0.702 | 0.731 | 0.715 |
| CNN from scratch | log-Mel, window 1024 | 0.704 | 0.664 | 0.728 | 0.699 |
| CNN from scratch | log-Mel, window 2048 | 0.700 | 0.706 | 0.692 | 0.699 |
| CNN from scratch | CQT | 0.707 | 0.620 | 0.701 | 0.676 |
| Frozen Cnn14 + linear layer | PANNs embeddings | 0.866 | 0.858 | 0.867 | 0.864 |

The representations differ less (0.676 to 0.715) than the seeds of one representation, so none wins. The log-Mel with window 1024 stays, because it is the PANNs setting. The frozen Cnn14 beats the CNN by 0.165 and varies much less between seeds.


# Dataset v2 (10.11.26)

The v1 models always pick one of their classes, even with silence or normal home sounds (silence gives phone), so at home they would raise false alarms. v2 adds the sounds that must not alert.

1920 clips in 17 classes (619 from ESC-50, 1301 from FSD50K), with the same steps and split as v1 (70/15/15, an uploader never in two splits). The `class` column is what the model learns; `subclass` keeps the original sound, so classes can be regrouped without rebuilding the dataset. The detector, not the model, decides which classes alert, and the user can change it in the app.

- **Alert classes** (alert by default, 160 clips each): alarm (generic alarm), siren (emergency services), glass_breaking, door_knock_bell (knock or doorbell).
- **Classes that can be turned on** (off by default, 160 clips each): door_slam, crying (baby or adult), scream_shout (scream, shout or yell).
- **Home sounds** (never alert, 80 clips each): speech (speech or laughter), cough_sneeze, music (music or singing), clinks (dishes, cutlery or coins), water_cooking (tap, sink, dripping, toilet flush, frying or boiling), appliances (vacuum cleaner, washing machine, fan, printer or microwave), typing_paper (typing, writing, paper or zipper), pets (dog or cat), footsteps_furniture (footsteps, drawers, cupboards or creaking door), outdoors (rain, wind or traffic).

| Reason | Description | Solution |
| --- | --- | --- |
| Home sounds | The datasets have many more labels than needed | Cover the common sounds of a home that must not alert; leave out body sounds, building work and outdoor engines |
| Sounds that may alert later | Training door slams, crying or screams as "other" would teach the model to ignore them | Give them their own classes, off by default, so they can be turned on |
| Clips close to an alert | Clinking glasses, ringtones, bells, beeps, explosions or ticking clocks would teach the model to ignore near-alerts | FSD50K clips with these labels can only go to alert classes |
| Clips with several labels | A clip can have Cough and Speech, or Singing and Music | The most specific label wins |
| phone removed | FSD50K Telephone mixes rings, dial tones and keypad beeps, ESC-50 has no phone class, and in a first v2 phone gave many false positives. A mobile phone already alerts its owner when it rings | Remove the class |


# MVP for dataset v2 (02.12.26)

The detector and the page used the 5 classes of v1 (with phone) and the v1 test clips. Now they use the 17 classes of v2, its test clips and only the models trained on v2.

| Reason | Description | Solution |
| --- | --- | --- |
| Classes of v2 | The page only knew the 5 classes of v1 and failed with the 17 of a v2 model | Name and icon for the 17 classes; phone removed |
| Classes that can be turned on | Door slam, crying and scream or shout had no vibration pattern | Patterns different from each other and from the alert classes: one long pulse, five short ones, one long and one short |
| Events on at start | Every event with a pattern was on at start | Only the 4 alert classes start on; the other 3 start off; home sounds cannot be turned on |
| Simulations | They used the v1 test clips and only events with a pattern | Use the v2 test clips, and add a menu to simulate a home sound and check it does not alert |
| Models in two folders | The final model is in results_v2/models (Colab); models/ has older runs with the same name | Look in both folders, add more with --models-dir, and show the full path so files with the same name are not confused |


# Vibration patterns chosen by the user (02.12.26)

Each event had a fixed pattern. Now the user picks one in the page from 18 patterns, which differ in the number of pulses (1 to 9), their length and their rhythm.

| Reason | Description | Solution |
| --- | --- | --- |
| Personal patterns | A fixed pattern can be hard to recognise, or two events can feel alike | A menu next to each event; the alerts, the Test button and the wristband use the chosen pattern |
| At most about 3 s | The siren pattern lasted 4.2 s, too long for an alert | Three pulses of 0.9 s (3.3 s); the other default patterns stay |
| Shared patterns | Two events that are on with the same pattern cannot be told apart | Allowed, with a warning in the page |
| Commands from the page | A page could send a home sound or a pattern that does not exist | The server only accepts the 7 classes that can alert and the patterns of the list, and returns an error otherwise |
| Persistence | Saving the choice needs a settings file | Keep it in memory while the server runs; after a restart the default patterns come back |
