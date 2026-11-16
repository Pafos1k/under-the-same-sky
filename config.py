"""
Under the Sky -- every tunable number lives in this file.

Distances are in METRES on the real floor. They are converted to projector
pixels using the active area size below (FLOOR["width_m"], optional
FLOOR["length_m"]), so rings and link distances stay sensible whatever
footprint the projector covers. Brightness values are 0..1 multipliers.
"""

# --- Floor / active area --------------------------------------------------
FLOOR = dict(
    # Physical size of the active rectangle (the four calibration markers).
    # Measure marker 1 -> 2 for width and 2 -> 3 for length with a tape.
    width_m=3.0,
    length_m=None,           # None = derive from the projected aspect ratio
    black_outside=True,      # keep everything outside the active area black
    default_inset=0.04,      # active area before calibration (fraction of output)
)

# --- Output window --------------------------------------------------------
DISPLAY = dict(
    fps=60,
    windowed_size=(1280, 720),
    bloom=True,              # soft glow pass around people and threads
    bloom_downscale=6,       # bigger = wider, cheaper glow
    bloom_strength=0.9,
    bloom_every=2,           # recompute the glow layer every N frames (speed)
)

# --- People (rings around feet) -------------------------------------------
PEOPLE = dict(
    ring_radius_m=0.17,      # ring around the feet (smaller, so 7+ people fit)      # main ring radius
    ring_brightness=0.75,
    pool_brightness=0.55,    # soft light pool under the feet
    outer_rings=True,        # faint layered rings around the main ring
    orbit_particles=7,       # particles circling each person
    follow_time_s=0.07,      # smoothing: lower = snappier, higher = floatier
    bloom_time_s=0.9,        # how long a new ring takes to open
    fade_time_s=0.8,         # how long a ring takes to vanish when a person leaves
    # each tracked person keeps one accent colour (8, so a full floor stays distinguishable):
    # cyan, violet, amber, mint, rose, gold, coral, sky blue
    accents=[(90, 215, 255), (175, 135, 255), (255, 190, 95), (120, 255, 195), (255, 135, 195),
             (255, 230, 90), (255, 115, 90), (110, 160, 255)],
    orbit_arcs=2,            # soft orbital arcs in the person's colour
    orbit_periods_s=(17.0, 20.0),   # seconds per revolution (constant: more people never spin faster)
    arc_stars=3,             # small stars drifting along each arc
    arrival_stable_s=0.6,    # track must be steady inside the floor this long to "arrive"
    dropout_grace_s=0.5,     # brief camera dropouts don't count as leaving
    rejoin_radius_m=0.7,     # a re-acquired track this close is the same person...
    rejoin_s=3.0,            # ...if it was lost less than this long ago (same colour, no ripple)
    respond_s=1.3,           # brief brightening when someone's ripple reaches you
    calm_ease_s=2.5,         # how gently brightness settles when threads come and go
    trail_step_m=0.09,       # stardust grain every N metres walked (0 = off)
    trail_life_s=1.2,
)

# --- Links (threads between people) ---------------------------------------
LINKS = dict(
    link_distance_m=1.6,     # people closer than this can connect
    break_distance_m=2.1,    # threads break past this (hysteresis)
    hold_time_s=1.0,         # how long two people must pause near each other
    pause_speed_m_s=0.45,    # slower than this counts as "paused"
    grow_time_s=0.9,         # thread grows from both people to the middle
    dissolve_time_s=1.8,     # thread fades into stars when people separate
    thread_brightness=0.75,   # rings > threads > background
    thread_width_m=0.010,
    pulse_speed_m_s=1.5,
    break_grace_s=0.5,       # must stay out of range this long before a thread fades
    reply_delay_s=1.4,       # the answering pulse comes back from the other person
    after_arrival_s=1.6,     # threads wait until the arrival ripple has gone out
    pulse_repeat_s=None,     # None = one pulse each way, then quiet (or seconds to repeat)
    prompt_pulse_s=2.6,      # pulses while a shared prompt is showing
    max_links=12,            # keeps the floor readable with 7+ people
    max_links_per_person=2,
    memory_stars=True,       # a few stars linger where a thread dissolved
    memory_star_life_s=25.0,
)

# --- Background sky --------------------------------------------------------
SKY = dict(
    star_density=260,        # stars per megapixel of output
    star_brightness=1.0,
    nebula_brightness=1.0,     # bright and saturated: the room lights are on
    drift_px_s=2.0,          # very slow drift of the haze and stars
    big_stars=14,            # foreground stars with soft halos
    shooting_star_every_s=(6, 16),    # only while the floor is empty
    galaxy_every_s=(60, 140),
)

# --- Arrival ripple ----------------------------------------------------------
RIPPLE = dict(
    enabled=True,
    speed_m_s=1.1,           # how fast the wave travels across the real floor
    max_radius_m=4.5,        # fades out by this distance
    brightness=0.45,
)

# --- Live tuning (laptop keys, saved to tuning.json) -------------------------
#   [ ]  glow     ; '  stars     , .  nebula
TUNE = dict(glow=1.0, stars=1.0, nebula=1.0)
TUNE_FILE = "tuning.json"

# --- Shared prompts (L key toggles) ------------------------------------------
PROMPTS = dict(
    enabled=True,
    first_after_s=0.0,       # can appear right away
    after_link_s=1.5,        # just after the thread grows and the first pulse goes out
    chance_per_s=50.0,       # immediately once eligible
    show_s=12.0,
    fade_s=1.6,
    cooldown_s=10.0,         # at most one prompt at a time, short rest between
    text_height_m=0.065,
    questions=[
        "What makes you feel part of something bigger?",
        "What brings you back to yourself?",
        "Who taught you to look up?",
        "What is a small thing that feels like home?",
        "What are you hoping for lately?",
        "When did a stranger last change your day?",
    ],
)

# --- Sound (V key toggles; muted by default) ---------------------------------
SOUND = dict(enabled_at_start=False, volume=0.35)

# --- Demo mode (keyboard people) ------------------------------------------
DEMO = dict(
    move_speed_m_s=1.2,
    start_a=(0.15, 0.55),    # normalized position inside the active area
    start_b=(0.85, 0.45),
)

# --- Fallback fixed spots (Z / X) -----------------------------------------
SPOTS = dict(
    a=(0.38, 0.50),          # normalized inside active area; close enough to link
    b=(0.62, 0.50),
)

# --- Live tracking ----------------------------------------------------------
TRACKING = dict(
    model="yolo11n-pose.pt",  # downloaded automatically on first live run
    # Phone IP (DroidCam app streams directly; Deactivate it in DroidCam Client first),
    # a device name like "USB2.0 FHD UVC WebCam", or an OpenCV index like 0.
    camera="10.6.157.250",
    camera_size=(1280, 720),
    imgsz=512,                # detection runs on the floor area only, so this is enough (faster)
    device=None,              # None = auto (GPU if available), or "cpu", "0"
    person_conf=0.35,
    ankle_conf=0.45,
    use_bbox_fallback=True,   # if ankles are hidden, use bottom of the box
    max_people=8,
    match_distance_m=0.9,     # max jump between frames for the same person
    min_hits=2,               # frames before a new person appears
    hold_lost_s=0.8,          # keep a lost person in place this long...
    smoothing=0.7,            # 0..1 per detection (higher = more responsive)
    predict=True,             # place rings where people are now (velocity x camera delay)
    predict_max_s=0.35,
    cpu_threads=4,            # cores for pose detection; the rest keep the projection smooth
    edge_margin_m=0.05,       # people outside the calibrated floor are ignored
)

DEFAULT_SCENE = "sky"
CALIBRATION_FILE = "calibration.json"

# --- Auto calibration (U key) ----------------------------------------------
AUTOCAL = dict(
    # tape colour in OpenCV HSV (H 0-180). Blue painter's tape ~ 95-130.
    tape_hsv_low=(95, 90, 50),
    tape_hsv_high=(130, 255, 255),
    tape_inset=0.0,          # shrink the tape quad toward its centre (0.02 = 2%)
    settle_s=2.0,            # wait for the phone camera to show the new image (stream delay + exposure)
    timeout_s=8.0,
    frames=5,                # fresh camera frames read per pattern
    coverage_min_hull=0.12,  # reliable markers must span this much of the image (0..1), plus every quadrant
    verify_tol_m=0.06,       # verification targets must land within this distance
    camera_at_bottom_edge=True,   # camera stands at the projector side looking toward the posters
)
