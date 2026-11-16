<p align="center"><img src="docs/img/install_wide.jpg" alt="Under the Same Sky: a projected night sky on a taped floor, framed by two poster easels" width="100%"></p>

<h1 align="center">Under the Same Sky</h1>
<p align="center"><i>We are not meant to shine alone.</i></p>
<p align="center">
  <a href="https://pathseekingscholar.github.io/under-the-same-sky/"><b>Project website</b></a> ·
  <a href="https://pathseekingscholar.github.io/under-the-same-sky/story.html">Full story</a> ·
  <a href="docs/Under_the_Same_Sky.pdf">PDF</a>
</p>

A projector turns the floor into a night sky. Step onto it and an orbit of light
opens around your feet. Pause near someone for about a second and a thread of light
grows between you, with a pulse travelling down it, and a quiet question appears.
Walk apart and the thread dissolves back into stars.

Built in one afternoon at the Hatchery (Group 4) around a single question:
*"When have you felt connected to something bigger than yourself, without anyone
telling you what it meant?"*

| Two people, one thread | A constellation of five | Ring under the feet, live |
|---|---|---|
| ![](docs/img/prog_3_thread.jpg) | ![](docs/img/prog_4_constellation.jpg) | ![](docs/img/ring_on.jpg) |

## Team

| | Role | |
|---|---|---|
| **Vedarsh Mishra** ([@pathseekingscholar](https://github.com/pathseekingscholar)) | Software & tracking | Pose tracking pipeline, rendering the sky, calibration and auto-calibration, teach placement, simulation and tests |
| **Uladzislau (Vlad) Hoila** ([@Pafos1k](https://github.com/Pafos1k)) | Concept, space & testing | The guiding question and experience design, posters and visual identity, physical setup (projector, tape, easels, camera), walking the floor to test and tune tracking |

## How it works

```
phone camera (DroidCam MJPEG) -> YOLO11 pose (ankles -> foot point) -> tracker (stable IDs)
   -> homography camera px -> floor metres -> Pygame sky (rings, threads, ripples) -> projector
```

Python + Pygame (floor output) + OpenCV (laptop control window, calibration) +
Ultralytics YOLO pose (`yolo11n-pose.pt`, downloaded automatically on first run).
All visuals are drawn live; no video files or Blender needed.

| File | What it does |
|---|---|
| `main.py` | App, windows, keys, calibration flows (U / C / G / Y) |
| `tracker.py` | Camera readers (webcam, DroidCam, ffmpeg) and the pose + tracking thread |
| `world.py` | People, arrivals, ripples, threads, triangles, prompts, floor geometry |
| `scenes.py`, `glow.py` | The three skies and the additive glow sprite renderer |
| `autocal.py`, `calibration.py` | ArUco marker grids, robust fit, verification, saved calibration |
| `teach.py` | Teach placement: correct ring positions by clicking |
| `sim.py`, `audio.py` | Scripted 0-7 person simulation; optional quiet ambience |
| `selftest.py`, `simtest.py`, `calibtest.py` | Automated tests |
| `docs/` | The project website (GitHub Pages), photos, posters and the full story |

## Install (Windows, once)

```bash
python -m venv .venv
```
```bash
.venv\Scripts\python -m pip install -r requirements.txt
```

The pose model `yolo11n-pose.pt` downloads automatically the first time tracking starts.

## Launch

Demo, no camera (two keyboard people):
```bash
.venv\Scripts\python main.py --demo
```

Live, webcam + pose tracking:
```bash
.venv\Scripts\python main.py
```

### Using DroidCam (phone as the camera)

The phone app streams directly to Under the Sky over Wi-Fi. The phone allows **one
connection at a time**, so in **DroidCam Client click Deactivate** (or close it) first.
Then run:
```bash
.venv\Scripts\python main.py --camera 10.6.157.250
```
(Use the IP the phone app shows. `config.py` → `TRACKING.camera` sets the default.)
If the phone is busy, the control window says so and keeps retrying every 2 s.
DroidCam's *virtual webcam* shows only green unless the client feeds it, so the
direct IP route is the reliable one. Other cameras: `--camera "USB2.0 FHD UVC WebCam"`
or `--camera 0` (see `--list-cameras`).

Useful flags: `--camera 1`, `--display 1`, `--windowed`, `--fullscreen`,
`--scene water`, `--width-m 3.5 --length-m 2.8`, `--list-cameras`, `--list-displays`.

If a second display (the projector) is connected, the floor opens **borderless
fullscreen on it automatically**. With one display it opens in a window
(`--fullscreen` to fill the laptop screen). The laptop always gets the
**control window**: camera preview, foot markers, track IDs, floor minimap, and status.
Nothing debug-related is drawn on the floor.

## Controls (in either window)

| Key | Action |
|---|---|
| `1` `2` `3` | Under the Sky / Still Water / Temple Light (positions and threads carry over) |
| `M` | demo people on/off |
| `W A S D` | move demo person A (hold keys in the floor window; taps nudge in the control window) |
| arrows | move demo person B |
| mouse drag | drag the nearest demo person (floor window or minimap) |
| `Q` / `P` | demo person A / B steps on or off the floor |
| `R` | reset demo positions |
| `Z` / `X` | **fallback**: fixed glowing spot A / B on or off (they are close enough to link) |
| `T` | live tracking on/off |
| `K` | next camera (0 to 4) |
| `U` | **auto-calibrate** from the blue tape frame (projected ArUco markers, no clicking) |
| `C` | manual calibrate |
| `G` | type the measured floor size (width, length) for the current calibration |
| `Y` | **teach placement**: a friend stands still, you click where the ring should be (see below) |
| `J` | simulated 0–4 people (scripted: empty → solo → pair → triangle → web → crossing → leaving) |
| `N` | skip to the next simulation stage |
| `L` | shared prompts on/off |
| `V` | quiet ambience on/off (muted by default) |
| `[` `]` | glow down / up — laptop only, saved to `tuning.json` |
| `;` `'` | stars down / up |
| `,` `.` | nebula down / up |
| `F` / `F11` | toggle fullscreen |
| `H` | hide/show help in the control window |
| `Esc` | press twice to quit (once cancels calibration or size entry) |

## What people see

- **Empty floor:** a quiet sky. Slow indigo/violet nebula, stars drifting at different
  speeds, soft-haloed foreground stars, and (rarely) a shooting star or a faint galaxy.
- **One person:** calm. A ring at their feet and two soft orbital arcs in their own colour,
  revolving slowly (17 s and 20 s per turn) with a few small stars drifting along them.
  It stays centred as they walk and keeps turning gently when they stand still.
- **A new person arrives:** once their track has been steady inside the floor for ~0.6 s,
  their orbit blooms and **one** soft wave goes out in their colour. When it reaches someone
  else's orbit, that orbit briefly brightens (it never changes colour). A brief camera
  dropout, or a track that's lost and found again within 3 s, is the same person: same
  colour, no new wave.
- **Connections, after the wave:** two people who stay within ~1.6 m for about a second get a
  thread between their rings, with one small pulse each way. Then it stays quiet. More people
  make a sparse constellation: about 2 threads each, and a newcomer always gets one. Orbits
  never spin faster; connections only make them a little brighter.
- **Back to one:** when the others leave, the last person's orbit eases back to calm.
- **Prompts** (optional, `L`): now and then a quiet question beside a pair's thread.

Colours stay fixed per person while they're tracked (cyan, violet, amber, mint, rose).

Brightness order: rings > threads > background. If the floor is light, raise
`'` (stars), `.` (nebula) and `]` (glow) from the laptop until the sky reads.

Start straight into the scripted demo:
```bash
.venv\Scripts\python main.py --sim
```
(Add `--camera 10.6.157.250` to keep live tracking on at the same time.)

## Calibration (redo whenever the camera or projector moves)

**Fastest: press `U`** with the floor and the camera's view clear (~20 s). It:
1. shows a numbered marker grid and waits until the camera really shows it (the phone feed
   runs ~2 s behind), matching every marker by its number - no assumption about which way the
   camera faces or that markers look square;
2. fits the camera-to-projector mapping robustly (bad or misread markers are thrown out) and
   checks that reliable markers cover **all four quadrants** - count alone never counts. If not,
   it retries with larger markers kept off the edges, then with markers **pre-shaped to look
   square to the camera** (tall at the far end, so a low camera can read them);
3. finds the blue tape (only blue on or around the lit floor - not the posters) and keeps the
   projector footprint and the tape separate: the play area is their overlap;
4. **verifies**: projects a centre spot and four corner targets and checks each lands where
   predicted (named by the floor's edges: top = poster side, bottom = projector side, left/right
   as seen from the bottom edge). Soft/blurry spots are flagged as a focus/placement issue.

If any target fails, nothing changes: your previous calibration is kept, press `U` to retry
or `C` to match corners by hand. The control window shows the footprint (magenta), tape (blue),
play area (green) and each target's result; the frames used are saved in `calib_frames/`.

**Nothing is saved yet.** The new floor shows as a preview, and the control window asks for the
**measured width** (marker 1 to 2) and **length** (marker 2 to 3) in metres. Type each one
and press Enter (Enter on its own keeps the current value). Then it saves, and your previous
file is kept as `calibration_backup_<date>_<time>.json`. **Esc** throws the preview away and
keeps your current calibration. Ring size, ripple travel and link distance all use these
measurements, so a bigger floor feels the same at human scale. `G` re-enters the size later.

**Expanding the floor:** move or zoom the projector, re-tape the new usable area, press `U`,
and type the new measurements. People outside the calibrated area are ignored.

Manual alternative:

1. Press `C`. The floor shows four white numbered crosshairs on black.
2. Drag them, on the floor window or in the minimap, to the corners of the floor
   area you want. **Any 4-corner shape works**, so you can follow tape or tiles. For
   fine placement press `1`–`4` to select a marker and nudge it with the arrow keys.
   That shape becomes the **active area**; everything outside it stays black.
   `Enter` to continue. (The camera step just asks you to click the crosshair
   labelled 1, then 2, 3, 4, wherever they ended up.)
3. In the control window's camera preview, click crosshairs **1, 2, 3, 4 in order**
   (`Backspace` undoes a click). The calibration saves to `calibration.json`.
4. Measure marker 1 to 2 (width) and 2 to 3 (length) with a tape and pass
   `--width-m` and `--length-m` once. They're saved too. Ring size and link distances are in
   metres, so they scale to the real floor.

Without a camera, step 3 is skipped and only the active area is saved.

## Teach placement (Y) - fix where rings land

After `U` or `C`, if rings sit beside people's feet instead of under them:
1. Press **`Y`**. The mouse cursor appears on the floor as a big crosshair.
2. Your friend stands still somewhere on the floor. Move the cursor onto their feet and click.
   Optional: **Up/Down** makes the ring bigger/smaller at that spot.
3. Repeat at **5-9 spots spread over the floor** (corners, middle, near, far).
4. **Enter** saves (`teach.json`), **Backspace** removes the last spot, **Esc** cancels, **0** clears it.

The control window reports how far off the rings were and how far off they are now.
This corrects everything at once (camera angle, a camera facing the projector, foot height,
lens). It is separate from `calibration.json`. Changing only the size (`G`) keeps it;
a new `U`/`C` retires it (kept as `teach_backup_*.json`) - teach again.

## Tuning

Everything is in `config.py`: ring size/brightness, link distance, hold time,
pause speed, pulse speed, max links, star density, tracking confidence, hold time
for lost people, and smoothing. Most-touched values:

- `LINKS.link_distance_m` (1.6) / `break_distance_m` (2.1)
- `LINKS.hold_time_s` (1.0) and `pause_speed_m_s` (0.45)
- `PEOPLE.ring_radius_m` (0.24), `ring_brightness`, `pool_brightness`
- `TRACKING.ankle_conf`, `use_bbox_fallback`, `hold_lost_s`, `smoothing`
- `LINKS.max_links` (6) / `max_links_per_person` (3) for crowds

## How tracking works

A background thread reads the webcam and runs YOLO pose. Each person's floor point
is the average of their confident ankle keypoints. If no ankle is confident, it falls
back to the bottom-centre of the person's box. Points go through the calibration
homography into projector space, then get matched to tracks frame to frame.
Tracks need 2 hits to appear, are smoothed, held in place for 0.8 s when lost,
then fade. Rendering runs separately at ~45–60 fps while inference runs at whatever
rate the CPU allows. Frames stay in memory for the preview and are never saved.

## Self-test

```bash
.venv\Scripts\python selftest.py
```
and
```bash
.venv\Scripts\python simtest.py
```
`selftest.py` runs the core moment headless (ring, pause, thread, pulse, scene switch,
separation, dissolve, crowd link cap) and writes snapshots to `shots/`. `simtest.py` plays the 0–4 person
script on a skewed floor and checks every stage, flicker, stale links, that nothing is drawn
outside the mask, prompts, the calibration round-trip, and that `calibration.json` is unchanged.

## Venue checklist

- [ ] Projector set as an **extended** display (Win+P, then Extend), at its native resolution
- [ ] Run `main.py --list-displays` and confirm the projector is listed; floor opens on it
- [ ] Mount the camera high and as overhead as possible, with feet visible across the whole area
- [ ] `--list-cameras`, then pick the right one with `--camera N` (or `K`)
- [ ] Press `C`, place markers on the clean floor area, click them in the preview
- [ ] Tape-measure the area and relaunch with `--width-m` / `--length-m`
- [ ] Walk the four corners and the centre; the ring should sit at your feet
- [ ] Two people: pause ~1 m apart, check the thread forms in about 1 s and dissolves when apart
- [ ] Dim the room; adjust `ring_brightness` / `star_brightness` if the projector is weak
- [ ] If tracking is shaky, press `T` (off) and use `Z` / `X` fixed spots
- [ ] Laptop on power, sleep disabled, notifications off
