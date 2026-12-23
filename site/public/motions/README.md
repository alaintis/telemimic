# Human motion references

The data used in this project was obtained from [mocap.cs.cmu.edu](http://mocap.cs.cmu.edu/). The database was created with funding from NSF EIA-0196217. The CMU FAQ permits copying, modification and redistribution of the motion data. [CMU usage terms](http://mocap.cs.cmu.edu/faqs.php)

| Replay | CMU take | Excerpt | Motion rate |
| --- | --- | --- | --- |
| Salsa dance | [60_02](http://mocap.cs.cmu.edu/subjects/60/60_02.amc) | First 7.00 seconds | 60 Hz |
| Wave and direct traffic | [13_26](http://mocap.cs.cmu.edu/subjects/13/13_26.amc) | First 7.00 seconds | 120 Hz |
| Walk | [05_01](http://mocap.cs.cmu.edu/subjects/05/05_01.amc) | 4.98 seconds | 120 Hz |

The excerpts are recorded human performances. Acclaim forward kinematics supplies joint directions. TeleMimic maps them onto its 24-joint SMPL-compatible feature layout, normalizes segment lengths, aligns starting heading and resamples to 50 Hz. Each little-endian float32 frame stores 72 local joint coordinates and a row-major 3 × 3 world root rotation. The inset displays the pose relative to the pelvis. Global translation is outside this actor input. The SMPL encoder and the teleop encoder come from update 28,828 and share the same action decoder.

The source ASF skeletons are in the same directories as the AMC takes, named 60.asf, 13.asf and 05.asf. To regenerate the three files, download the skeletons and AMC files into one directory and run [prepare_replays.py](https://github.com/alaintis/telemimic/blob/main/site/prepare_replays.py) with that directory as its argument. The conversion uses NumPy and SciPy.
