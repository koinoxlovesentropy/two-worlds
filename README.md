# two-worlds

Two Earths drift together, two mountains touch, and both planets start again as one spiral.
A seamless pixel art loop in Python, numpy and GLSL (moderngl), no 3D engine.

<img src="cover.jpg" width="320" alt="two-worlds">

It begins in space and falls through the clouds to a city by the water. A second mountain comes
down from the sky, upside down. When the peaks meet, the light between them opens like a window
and the crust of both worlds cracks into plates. The pieces swirl around one bright core, the
core splits in two, and every plate goes back to its own place on its own world.

## Run

```
pip install -r requirements.txt
python two_worlds.py                          # live preview, space restarts, esc quits
python two_worlds.py --snap 0,6,9.8           # save frames as PNG to ./snaps
python two_worlds.py --video two_worlds.mp4   # render the full 16 s loop (needs ffmpeg)
```

Needs a GPU with OpenGL 4.3, so it won't run on macOS. Only tested on Windows with an NVIDIA
card. The music, the lyrics and the scrolling code in the Instagram version aren't part of this,
and the scenes in space sit a bit lower because of that.

## How it works

Every scene is drawn with 4x4 samples per cell, but a sample is never a color. It is a number in
a palette of 84. The samples of a cell vote, the winner fills the cell, and the 270x480 cells are
enlarged four times without smoothing.

A cell also remembers its last number and only changes it when the light has clearly changed.
Without that, the edges of the colors would flicker whenever the camera moves.

The planets and the mountains are real places. The mountain below is Erciyes in Turkey, the one
above is Mount Rainier, and both are ray marched from elevation data. The city isn't real: 26
buildings and a tower placed by hand, plus their mirror image in the water.

Each world is broken into 300 plates that fit together. Where a plate is only depends on the
time, so the way into the spiral and the way home are just two more blends, and the last frame
runs into the first.

## Data

The files in `data` are smaller versions of public data:

- Earth by day and night, clouds of 2023-06-21 and 2023-08-28: NASA (Blue Marble, Black Marble, VIIRS)
- Elevation: Terrain Tiles on AWS. SRTM and 3DEP terrain data courtesy of the U.S. Geological Survey

## License

[PolyForm Noncommercial 1.0.0](LICENSE) for the code. Run it, learn from it, change it and share it, but
not for anything commercial, and keep the notice at the top of the license. The data belongs to the
sources above.
