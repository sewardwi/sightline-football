# Attribution

## SoccerTrack v2

Sightline is built and tested on **SoccerTrack v2** by Atom Scott, Ikuma Uchida, Kento Kuroda, Yufi Kim and Keisuke Fujii.

- Project page: <https://atomscott.github.io/SoccerTrack-v2/>
- Data: <https://huggingface.co/datasets/atomscott/soccertrack-v2>
- Code: <https://github.com/AtomScott/SoccerTrack-v2>
- Paper: <https://arxiv.org/abs/2508.01802>

**Data licence.** The dataset is released under the [Creative Commons Attribution 4.0 International licence (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/), which allows academic and commercial use with attribution. `make download` fetches the data into `data/`, which git ignores. The only dataset content in this repository is a test fixture: 30 seconds of match 132877's first half (`tests/fixtures/real_clip_tracks.parquet` and `real_clip_events.parquet`), adapted from SoccerTrack v2 by converting it to Parquet and adding velocities.

**Derived material.** Anything Sightline shows or publishes that comes from the data, such as demo replays, incident cards, figures and tables, is adapted material and must carry this credit, with a link to the licence where the medium allows. Use this line in the demo footer and in figure captions:

> Adapted from SoccerTrack v2 by Atom Scott, Ikuma Uchida, Kento Kuroda, Yufi Kim and Keisuke Fujii, licensed under CC BY 4.0.

**Code licence.** SoccerTrack v2's code is MIT-licensed ("Copyright (c) 2025 Atom Scott and SoccerTrack v2 contributors"). If Sightline copies any of it, for example from the upstream download script that M1 wraps, keep that copyright notice and the MIT licence text with the copied code.

## Citation

The maintainers ask that research using the dataset cite the paper:

```bibtex
@article{scott2025soccertrackv2,
  title   = {{SoccerTrack v2}: A Full-Pitch Panoramic Video Dataset for Game State Reconstruction and Ball Action Spotting},
  author  = {Scott, Atom and Uchida, Ikuma and Kuroda, Kento and Kim, Yufi and Fujii, Keisuke},
  journal = {arXiv preprint arXiv:2508.01802},
  year    = {2025},
  url     = {https://arxiv.org/abs/2508.01802}
}
```

A journal version is in preparation, so check the project page for an updated citation before the write-up goes out.
