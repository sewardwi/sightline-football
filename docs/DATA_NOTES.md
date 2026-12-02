# Data notes

What the real SoccerTrack v2 files contain, recorded from inspecting them rather than from the dataset's spec. Read this at the start of every session.

Nothing is recorded yet. M1 fills this in after inspecting real GSR and BAS files. It should confirm or correct each quirk in the roadmap's "Data and interfaces" table, and record:

- how many `referee`-role tracks appear per frame (are assistants tracked?)
- whether a ball track exists
- gap statistics
- half lengths
- the frame rate and pitch size, which `config/default.yaml` currently assumes are 25 fps and 105 × 68 m
