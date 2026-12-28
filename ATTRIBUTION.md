# Attribution

Sightline is built and tested on two open datasets, both licensed under the [Creative Commons Attribution 4.0 International licence (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/), which allows academic and commercial use with attribution. `make download` fetches them into `data/raw/<dataset>/`, which git ignores. Each section below covers one dataset: what it is, the only content from it in this repository, and the credit line to use.

**Derived material.** Anything Sightline shows or publishes that comes from either dataset, such as demo replays, incident cards, figures and tables, is adapted material and must carry that dataset's credit line below, with a link to the licence where the medium allows. Material that uses both datasets carries both lines.

## SoccerTrack v2

Sightline uses **SoccerTrack v2** by Atom Scott, Ikuma Uchida, Kento Kuroda, Yufi Kim and Keisuke Fujii for player tracking and ball-action events from 10 university matches.

- Project page: <https://atomscott.github.io/SoccerTrack-v2/>
- Data: <https://huggingface.co/datasets/atomscott/soccertrack-v2>
- Code: <https://github.com/AtomScott/SoccerTrack-v2>
- Paper: <https://arxiv.org/abs/2508.01802>

**Content in this repository.** A test fixture: 30 seconds of match 132877's first half (`tests/fixtures/soccertrack/clip_tracks.parquet` and `clip_events.parquet`), adapted from SoccerTrack v2 by converting it to Parquet and adding velocities.

**Credit line** for the demo footer and figure captions:

> Adapted from SoccerTrack v2 by Atom Scott, Ikuma Uchida, Kento Kuroda, Yufi Kim and Keisuke Fujii, licensed under CC BY 4.0.

**Code licence.** SoccerTrack v2's code is MIT-licensed ("Copyright (c) 2025 Atom Scott and SoccerTrack v2 contributors"). If Sightline copies any of it, keep that copyright notice and the MIT licence text with the copied code. Sightline currently copies none: `sightline download soccertrack` reuses only the upstream download script's file patterns.

**Citation.** The maintainers ask that research using the dataset cite the paper. A journal version is in preparation, so check the project page for an updated citation before the write-up goes out.

```bibtex
@article{scott2025soccertrackv2,
  title   = {{SoccerTrack v2}: A Full-Pitch Panoramic Video Dataset for Game State Reconstruction and Ball Action Spotting},
  author  = {Scott, Atom and Uchida, Ikuma and Kuroda, Kento and Kim, Yufi and Fujii, Keisuke},
  journal = {arXiv preprint arXiv:2508.01802},
  year    = {2025},
  url     = {https://arxiv.org/abs/2508.01802}
}
```

## DFL open data (Bassek et al. 2025)

Sightline uses **An integrated dataset of spatiotemporal and event data in elite soccer** by Manuel Bassek, Robert Rein, Hendrik Weber and Daniel Memmert: official DFL position and event data from 7 German Bundesliga and 2. Bundesliga matches. It is where Sightline gets the positions of the referee and assistant referees.

- Data: <https://doi.org/10.6084/m9.figshare.28196177.v1> (figshare, version 1)
- Paper: <https://doi.org/10.1038/s41597-025-04505-y> (Scientific Data, 2025)

**Content in this repository.** A test fixture: 30 seconds of match DFL-MAT-J03WN1's second half (`tests/fixtures/dfl/clip_tracks.parquet`, `clip_ball.parquet` and `clip_events.parquet`), adapted from the dataset by converting it to Parquet, mapping its people to Sightline's roles and pitch sides, moving event positions to a centre origin, and adding velocities. It contains no personal names; people appear only as the dataset's `PersonId` codes. A second test fixture, `tests/fixtures/dfl/visibility_snapshots.json`, holds Sightline's visibility series for five incidents in that clip, computed from it, with people identified only by track number. `reports/candidates_report.md` holds counts and frame numbers of the candidate duels Sightline found in the dataset's two matches that track officials; it names no one and carries the credit line below. The tagger (`sightline serve`) shows replays adapted from the dataset, from the local data rather than the repository, with the credit line below in its footer; it shows shirt numbers, never names.

**Credit line** for the demo footer and figure captions:

> Adapted from "An integrated dataset of spatiotemporal and event data in elite soccer" by Manuel Bassek, Robert Rein, Hendrik Weber and Daniel Memmert (DFL data), licensed under CC BY 4.0.

**Citation.** Cite the dataset and the paper it accompanies:

```bibtex
@misc{bassek2025dfldata,
  title     = {An integrated dataset of spatiotemporal and event data in elite soccer},
  author    = {Bassek, Manuel and Rein, Robert and Weber, Hendrik and Memmert, Daniel},
  publisher = {figshare},
  year      = {2025},
  doi       = {10.6084/m9.figshare.28196177.v1},
  note      = {Dataset, version 1}
}

@article{bassek2025integrated,
  title   = {An integrated dataset of spatiotemporal and event data in elite soccer},
  author  = {Bassek, Manuel and Rein, Robert and Weber, Hendrik and Memmert, Daniel},
  journal = {Scientific Data},
  year    = {2025},
  doi     = {10.1038/s41597-025-04505-y}
}
```

Check the paper's page for its volume and article number before the write-up goes out.
