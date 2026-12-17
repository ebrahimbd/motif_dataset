"""Measure a segment at the frames used for captioning renders."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import hand_rules


FPS = 30
HAND_ACTIVITY_THRESHOLDS = json.loads(Path(__file__).with_name("hand_activity_thresholds.json").read_text())
PELVIS, L_HIP, R_HIP, SPINE3, NECK, HEAD = 0, 1, 2, 9, 12, 15
L_KNEE, R_KNEE, L_ANKLE, R_ANKLE, L_FOOT, R_FOOT = 4, 5, 7, 8, 10, 11
HAND0 = {"left": 25, "right": 40}    # first finger joint of each hand (15 per hand)
L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST = 16, 17, 20, 21
FEET = [L_ANKLE, R_ANKLE, L_FOOT, R_FOOT]
WRIST = {"left": L_WRIST, "right": R_WRIST}
CONTACT_HEIGHT_M = 0.06
CONTACT_SPEED_MPS = 0.35
SECONDS_PER_IMAGE, MIN_IMAGES, MAX_IMAGES = 0.7, 4, 14
PATH_STEP = FPS // 5                 # pelvis path length measured at 5 Hz
UPRIGHT_TILT_DEG = 35
FINGER_STEP = 3                      # finger angular speed measured over 0.1 s
WINDOW = 10                          # +-frames around an image frame for per-image finger activity
HINT_GESTURES = {"Closed_Fist": "Closed_Fist", "Open_Palm": "Open_Palm", "Pointing_Up": "Point(up)",
                 "Thumb_Up": "Thumb_Up", "Thumb_Down": "Thumb_Down", "Victory": "Victory"}
# Posture thresholds use pelvis height above the floor relative to standing pelvis height.
POSTURE = {"low_r": 0.5,          # below: pelvis at floor level (lying, sitting on the floor, deep crouch)
           "stand_r": 0.8,        # at or above: standing
           "lying_tilt": 60,      # trunk tilt from vertical, degrees
           "knee_up": 0.0,        # floor-level crouch: a knee at least this far above the pelvis (m)
           "over_feet": 0.3,      # crouch: pelvis within this horizontal distance of the ankle midpoint (m)
           "knee_floor": 0.15,    # kneeling: lower knee joint within this of the floor estimate (m)
           "bent_knee": 140,      # seat: mean knee angle below this (degrees, 180 = straight)
           "seat_ahead": 0.08,    # seat: each ankle this far ahead of the upper-body centre along the facing (m);
                                  # squats had the centre over or ahead of the ankles, stools 0.10-0.6 m behind
           "heels_ahead": 0.1}    # kneeling at floor level: mean ankle at most this far ahead of the upper body (m)
TRUNK = [PELVIS, 3, 6, SPINE3, NECK, HEAD]          # pelvis, spine1-3, neck, head: rough upper-body centre
# The floor estimate comes from the feet. A loose height limit also covers low surfaces.
HAND_FLOOR = {"floor": 0.10,       # lowest hand joint this close to the floor estimate: on the floor (m)
              "height": 0.25,      # or this close and at least below_pelvis under the pelvis joint (m)
              "below_pelvis": 0.08,
              "speed": 0.25,       # wrist speed below this, mean over +-smooth frames (m/s)
              "smooth": 5,
              "off_body": 0.15,    # hand centre at least this far from the thigh, shin and foot bones (m)
              "min_frames": 9}     # shortest interval listed in the whole-clip line (0.3 s)


def n_images(length):
    """Number of images for a segment of `length` frames: about one per 0.7 s, 4-14."""
    return int(np.clip(round(length / FPS / SECONDS_PER_IMAGE), MIN_IMAGES, MAX_IMAGES))


def image_frames(start, end, n=None):
    """Evenly spaced frame indices from the first to the last frame of [start, end)."""
    n = n_images(end - start) if n is None else n
    return np.unique(np.linspace(start, end - 1, n).round().astype(int))


def floor_height(joints):
    """Floor estimate for a whole motion: low percentile of the lowest foot joint."""
    return float(np.percentile(joints[:, FEET, 2].min(1), 2))


@lru_cache(maxsize=8)
def _standing_pelvis_height(model_path, betas):
    with np.load(model_path, allow_pickle=False) as model:
        shaped = model["v_template"] + model["shapedirs"][:, :, :len(betas)] @ np.asarray(betas)
        joints = model["J_regressor"] @ shaped
    return float(joints[PELVIS, 1] - joints[FEET, 1].min())


def standing_pelvis_height(betas, model_path):
    """Rest-pose pelvis height above the lowest foot joint in the Y-up model frame."""
    return _standing_pelvis_height(model_path, tuple(np.round(np.asarray(betas, float), 6)))


def _horizontal_unit(v):
    v = np.array(v, float)
    v[..., 2] = 0
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def facing(joints, root_orient=None, min_horizontal=0.5):
    """Horizontal facing direction per frame (unit vectors).

    From the hips; where the hip axis is close to vertical (lying on the side) and
    root_orient (Z-up axis-angle, as smplx_motion.load returns) is given, from the
    pelvis forward axis instead.
    """
    left = joints[:, L_HIP] - joints[:, R_HIP]
    fwd = np.cross(left, [0, 0, 1])
    flat = np.linalg.norm(fwd, axis=1) / np.maximum(np.linalg.norm(left, axis=1), 1e-9)
    fwd = _horizontal_unit(fwd)
    if root_orient is not None:
        bad = flat < min_horizontal
        if bad.any():
            fwd[bad] = _horizontal_unit(Rotation.from_rotvec(np.asarray(root_orient)[bad]).apply([0, 0, 1]))
    return fwd


def trunk_tilt(joints):
    """Angle of pelvis->neck from vertical per frame, degrees."""
    up = joints[:, NECK] - joints[:, PELVIS]
    return np.degrees(np.arccos(np.clip(up[:, 2] / np.linalg.norm(up, axis=1), -1, 1)))


def level(z, j):
    """Coarse height label of a wrist at height z for one frame of joints j."""
    if z < j[PELVIS, 2]:
        return "below-hip"
    if z < j[SPINE3, 2]:
        return "waist"
    if z < j[[L_SHOULDER, R_SHOULDER], 2].mean():
        return "chest"
    if z < j[HEAD, 2]:
        return "face"
    return "overhead"


def direction_label(v, fwd, up_cos=0.7):
    """up / down, else forward / back / left / right relative to the actor's facing fwd."""
    v = np.asarray(v, float) / max(np.linalg.norm(v), 1e-9)
    if v[2] >= up_cos:
        return "up"
    if v[2] <= -up_cos:
        return "down"
    left = np.cross([0, 0, 1], fwd)
    a, b = v @ fwd, v @ left
    if abs(a) >= abs(b):
        return "forward" if a > 0 else "back"
    return "left" if b > 0 else "right"


def path_length(xy, step=PATH_STEP):
    """Length of a (T,2) path sampled every `step` frames (plus the last frame)."""
    idx = np.r_[np.arange(0, len(xy), step), len(xy) - 1]
    idx = np.unique(idx)
    return float(np.linalg.norm(np.diff(xy[idx], axis=0), axis=1).sum())


def finger_speed(hand_pose, step=FINGER_STEP):
    """(T,45) axis-angle -> (T,) mean joint angular speed in deg/s over `step` frames (edge padded)."""
    r = np.asarray(hand_pose, float).reshape(len(hand_pose), 15, 3)
    angle = np.linalg.norm(r, axis=2, keepdims=True)
    axis = r / np.maximum(angle, 1e-9)
    q = np.concatenate([np.cos(angle / 2), np.sin(angle / 2) * axis], axis=2)
    if len(q) <= step:
        return np.zeros(len(q))
    dot = np.abs((q[step:] * q[:-step]).sum(2)).clip(0, 1)
    speed = np.degrees(2 * np.arccos(dot)).mean(1) * FPS / step
    pad = step // 2
    return np.r_[np.full(pad, speed[0]), speed, np.full(step - pad, speed[-1])]


def open_close_count(curl, open_deg=60.0, closed_deg=120.0):
    """State changes open<->closed of the mean 4-finger curl (T,5 from hand_rules.finger_curl), with hysteresis."""
    c = curl[:, [hand_rules.IDX, hand_rules.MID, hand_rules.RNG, hand_rules.PNK]].mean(1)
    state, changes = None, 0
    for x in c:
        new = "open" if x < open_deg else "closed" if x > closed_deg else state
        if state is not None and new != state:
            changes += 1
        state = new
    return changes


def reversals(rel, min_amp=0.08):
    """Direction reversals (each at least min_amp m) of a (T,3) wrist path along its main axis."""
    x = rel - rel.mean(0)
    if len(x) < 3 or not np.isfinite(x).all() or not x.any():
        return 0
    p = x @ np.linalg.svd(x, full_matrices=False)[2][0]
    direction, ext, turns = 0, p[0], 0
    for v in p[1:]:
        if direction == 0:
            if abs(v - ext) >= min_amp:
                direction, ext = np.sign(v - ext), v
        elif (v - ext) * direction > 0:
            ext = v
        elif abs(v - ext) >= min_amp:
            turns, direction, ext = turns + 1, -direction, v
    return turns


def _segment_distance(p, a, b):
    """Distance of points p (T,3) to segments a-b (T,3)."""
    ab = b - a
    t = np.clip(((p - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-9), 0, 1)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1)


def knee_angle(seg):
    """(T,2) hip-knee-ankle angle in degrees for left, right (180 = straight leg)."""
    out = []
    for hip, knee, ankle in ((L_HIP, L_KNEE, L_ANKLE), (R_HIP, R_KNEE, R_ANKLE)):
        u, v = seg[:, hip] - seg[:, knee], seg[:, ankle] - seg[:, knee]
        cos = (u * v).sum(1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-9)
        out.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return np.stack(out, 1)


def postures(seg, floor, standing, fwd, tilt=None):
    """Coarse posture label per frame of a segment (T,55,3), with the thresholds in POSTURE.

    r = pelvis height above the floor estimate / standing pelvis height of this body.
      lying       r < low_r and trunk tilt >= lying_tilt
      kneeling    r < low_r, both knees within knee_floor of the floor estimate and the ankles on average
                  at most heels_ahead ahead of the upper body (sitting back on the heels, on all fours)
      crouching   r < low_r, a knee at least knee_up above the pelvis and the pelvis over the feet
                  (horizontal pelvis-to-ankle-midpoint distance < over_feet)
      sit-floor   r < low_r otherwise (legs out in front, cross-legged, side-sitting)
      kneeling    low_r <= r < stand_r and the lower knee within knee_floor of the floor estimate
      sit-seat    low_r <= r < stand_r, knees bent (mean angle < bent_knee) and both ankles more than
                  seat_ahead ahead of the upper-body centre along the facing direction: the body would tip
                  back without a seat (the seat itself is inferred)
      squat/seat  low_r <= r < stand_r otherwise: a squat, lunge or deep knee bend, or a low stool with the
                  feet tucked under, which these joints cannot tell apart
      standing    r >= stand_r (also covers walking, jumping and bending over; see trunk tilt)
    """
    p = POSTURE
    tilt = trunk_tilt(seg) if tilt is None else tilt
    r = (seg[:, PELVIS, 2] - floor) / standing
    knees = seg[:, [L_KNEE, R_KNEE], 2] - floor
    angle = knee_angle(seg).mean(1)
    to_feet = seg[:, [L_ANKLE, R_ANKLE]].mean(1) - seg[:, PELVIS]
    to_feet[:, 2] = 0
    centre = seg[:, TRUNK].mean(1)                     # rough upper-body centre of mass
    ahead = np.stack([((seg[:, a] - centre) * fwd).sum(1) for a in (L_ANKLE, R_ANKLE)], 1)
    out = []
    for i in range(len(seg)):
        if r[i] < p["low_r"]:
            if tilt[i] >= p["lying_tilt"]:
                out.append("lying")
            elif knees[i].max() < p["knee_floor"] and ahead[i].mean() <= p["heels_ahead"]:
                out.append("kneeling")
            elif (knees[i].max() >= seg[i, PELVIS, 2] - floor + p["knee_up"]
                  and np.linalg.norm(to_feet[i]) < p["over_feet"]):
                out.append("crouching")
            else:
                out.append("sit-floor")
        elif r[i] < p["stand_r"]:
            if knees[i].min() < p["knee_floor"]:
                out.append("kneeling")
            elif angle[i] < p["bent_knee"] and ahead[i].min() > p["seat_ahead"]:
                out.append("sit-seat")
            else:
                out.append("squat/seat")
        else:
            out.append("standing")
    return out


def hand_floor_contact(seg, floor):
    """{side: (T,) bool} hand resting on the floor or a low surface, with the thresholds in HAND_FLOOR:
    the lowest wrist/finger joint within `floor` of the floor estimate, or within `height` of it and at
    least `below_pelvis` below the pelvis joint (hands in the lap of a seated person sit about level with
    the pelvis); wrist speed (mean over +-`smooth` frames) below `speed`; and the hand centre at least
    `off_body` from the thigh, shin and foot bones (a hand resting on the own leg does not count)."""
    p = HAND_FLOOR
    legs = [(L_HIP, L_KNEE), (L_KNEE, L_ANKLE), (L_ANKLE, L_FOOT), (R_HIP, R_KNEE), (R_KNEE, R_ANKLE),
            (R_ANKLE, R_FOOT)]
    kernel = np.ones(2 * p["smooth"] + 1) / (2 * p["smooth"] + 1)
    out = {}
    for side in ("left", "right"):
        hand = seg[:, [WRIST[side]] + list(range(HAND0[side], HAND0[side] + 15))]
        low = hand[:, :, 2].min(1) - floor
        speed = np.linalg.norm(np.gradient(seg[:, WRIST[side]], axis=0), axis=1) * FPS
        speed = np.convolve(np.pad(speed, p["smooth"], mode="edge"), kernel, mode="valid")
        centre = hand.mean(1)
        off = np.min([_segment_distance(centre, seg[:, a], seg[:, b]) for a, b in legs], 0)
        pelvis = seg[:, PELVIS, 2] - floor
        low_enough = (low < p["floor"]) | ((low < p["height"]) & (low < pelvis - p["below_pelvis"]))
        out[side] = low_enough & (speed < p["speed"]) & (off > p["off_body"])
    return out


def intervals(mask, min_frames=9):
    """[(start, end)] runs of True at least min_frames long."""
    m = np.r_[False, np.asarray(mask, bool), False]
    d = np.flatnonzero(np.diff(m.astype(int)))
    return [(int(a), int(b)) for a, b in zip(d[::2], d[1::2]) if b - a >= min_frames]


def activity_level(value, cuts):
    """low / mid / high for a deg/s value given {'p50':..,'p85':..} cuts."""
    return "low" if value < cuts["p50"] else "mid" if value < cuts["p85"] else "high"


def gesture_hints(motion, start, end, frames):
    """Rule-based gesture events within [start, end): [(side, name, t0, t1, first image, last image)]."""
    p = hand_rules.DEFAULTS
    out = []
    for side in ("left", "right"):
        hand = motion["pose_hand"][start:end, :45] if side == "left" else motion["pose_hand"][start:end, 45:]
        feat = hand_rules.hand_features({"joints": motion["joints"][start:end], f"{side}_hand_pose": hand}, side)
        for g, a, b in hand_rules.runs(hand_rules.classify(feat, p), p["min_frames"], p["max_gap"]):
            name = HINT_GESTURES.get(hand_rules.GESTURES[g])
            if name is None:
                continue
            inside = [k for k, f in enumerate(frames) if a <= f - start < b]
            out.append((side, name, a / FPS, b / FPS, inside[0] if inside else None, inside[-1] if inside else None))
    return sorted(out, key=lambda e: e[2])


def hand_rows(motion, start, end, frames, fwd, cuts):
    """Per-image hand direction and activity rows plus whole-clip hand lines."""
    j = motion["joints"]
    rows, lines = [], []
    for side in ("left", "right"):
        s = side[0].upper()
        hand = motion["pose_hand"][:, :45] if side == "left" else motion["pose_hand"][:, 45:]
        curl = hand_rules.finger_curl(hand[start:end])
        feat = hand_rules.hand_features({"joints": j[start:end], f"{side}_hand_pose": hand[start:end]}, side)
        states = hand_rules.finger_states(feat, hand_rules.DEFAULTS)
        index_row, thumb_row, palm_row = [], [], []
        for f in frames:
            jf, i = j[f], f - start
            wrist = jf[WRIST[side]]
            i0, i2 = jf[hand_rules.joint(side, hand_rules.IDX, 0)], jf[hand_rules.joint(side, hand_rules.IDX, 2)]
            p0 = jf[hand_rules.joint(side, hand_rules.PNK, 0)]
            t2, t3 = jf[hand_rules.joint(side, hand_rules.THB, 1)], jf[hand_rules.joint(side, hand_rules.THB, 2)]
            index_row.append(direction_label(i2 - i0, fwd[i]) if states[i, hand_rules.IDX] == hand_rules.EXT else "bent")
            thumb_row.append(direction_label(t3 - t2, fwd[i]) if states[i, hand_rules.THB] == hand_rules.EXT else "-")
            normal = np.cross(i0 - wrist, p0 - wrist)
            palm_row.append(direction_label(normal if side == "right" else -normal, fwd[i]))
        speed = finger_speed(hand[start:end])
        win = [speed[max(0, f - start - WINDOW):f - start + WINDOW + 1].mean() for f in frames]
        rows += [(f"{s} index points", index_row), (f"{s} thumb points", thumb_row),
                 (f"{s} palm faces", palm_row)]
        mean = float(speed.mean())
        if cuts:
            rows.append((f"{s} finger motion", [activity_level(w, cuts["window_deg_s"]) for w in win]))
            act = f"{activity_level(mean, cuts['segment_deg_s'])} for this dataset"
        else:
            rows.append((f"{s} finger motion", [f"{w:.0f}" for w in win]))
            act = "no dataset levels"
        lines.append(f"{side} fingers: mean joint speed {mean:.0f} deg/s ({act}), "
                     f"open/close changes {open_close_count(curl)}")
    return rows, lines


def label_runs(labels, min_frames):
    """[(label, start, end)] runs of equal labels at least min_frames long, in order."""
    out, a = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[a]:
            if i - a >= min_frames:
                out.append((labels[a], a, i))
            a = i
    return out


def spans_text(spans):
    return ", ".join(f"{a / FPS:.1f}-{b / FPS:.1f} s" for a, b in spans)


def support_facts(motion, start, end, *, model_path):
    """Measure posture and hand-floor contact for the caption checks.

    {"posture": [label per frame], "posture_share": {label: fraction}, "hand_floor": {side: (T,) bool},
     "hand_floor_share": {side: fraction}}
    """
    joints = motion["joints"]
    floor = floor_height(joints)
    seg = joints[start:end]
    fwd = facing(seg, motion["root_orient"][start:end])
    labels = postures(seg, floor, standing_pelvis_height(motion["betas"], model_path), fwd)
    share = {k: labels.count(k) / len(labels) for k in dict.fromkeys(labels)}
    hands = hand_floor_contact(seg, floor)
    return {"posture": labels, "posture_share": share, "hand_floor": hands,
            "hand_floor_share": {s: float(m.mean()) for s, m in hands.items()}}


def describe(motion, start, end, frames=None, *, model_path, activity=HAND_ACTIVITY_THRESHOLDS):
    """Summary text for segment [start, end) of a loaded motion (smplx_motion.load, Z-up, m).

    `frames` are the absolute image frames (default image_frames(start, end)).
    Activity percentiles map segment_deg_s and window_deg_s to p50 and p85.
    The paper's calibration is the default. Pass None for raw speeds.
    """
    joints = motion["joints"]
    floor = floor_height(joints)
    frames = image_frames(start, end) if frames is None else np.asarray(frames)
    rel = frames - start
    seg = joints[start:end]
    fwd = facing(seg, motion["root_orient"][start:end])
    fwd0 = fwd[0]
    left0 = np.cross([0, 0, 1], fwd0)
    root = seg[:, PELVIS] - seg[0, PELVIS]
    heading = np.degrees(np.unwrap(np.arctan2(np.cross(np.broadcast_to(fwd0, fwd.shape), fwd)[:, 2],
                                              (fwd * fwd0).sum(1))))
    tilt = trunk_tilt(seg)
    upright = tilt < UPRIGHT_TILT_DEG
    feet = {}
    for side, ids in (("L", [L_ANKLE, L_FOOT]), ("R", [R_ANKLE, R_FOOT])):
        height = seg[:, ids, 2].min(1) - floor
        speed = np.linalg.norm(np.gradient(seg[:, ids, :2].mean(1), axis=0), axis=1) * FPS
        feet[side] = (height < CONTACT_HEIGHT_M) & (speed < CONTACT_SPEED_MPS)

    def contact(i):
        l, r = feet["L"][i], feet["R"][i]
        return "both" if l and r else "L" if l else "R" if r else "none"

    def wrist(side, i):
        return level(seg[i, WRIST[side], 2], seg[i]) if upright[i] else "n/a"

    rows = [
        ("image", [str(k) for k in range(len(rel))]),
        ("time s", [f"{f / FPS:.1f}" for f in rel]),
        ("pelvis height m*", [f"{seg[f, PELVIS, 2] - floor:.2f}" for f in rel]),
        ("pelvis forward m", [f"{root[f] @ fwd0:+.1f}" for f in rel]),
        ("pelvis left m", [f"{root[f] @ left0:+.1f}" for f in rel]),
        ("heading deg (+left)", [f"{heading[f]:+.0f}" for f in rel]),
        ("trunk tilt deg", [f"{tilt[f]:.0f}" for f in rel]),
        ("feet on ground", [contact(f) for f in rel]),
    ]
    facts = support_facts(motion, start, end, model_path=model_path)
    hf = facts["hand_floor"]
    rows += [("posture", [facts["posture"][f] for f in rel]),
             ("hands on floor", ["both" if hf["left"][f] and hf["right"][f] else "L" if hf["left"][f]
                                 else "R" if hf["right"][f] else "-" for f in rel])]
    rows += [
        ("left wrist", [wrist("left", f) for f in rel]),
        ("right wrist", [wrist("right", f) for f in rel]),
    ]
    hrows, hlines = hand_rows(motion, start, end, frames, fwd, activity)
    rows += hrows
    width = max(len(v) for _, vals in rows for v in vals) + 1
    label = max(len(k) for k, _ in rows) + 1
    lines = [f"{k:<{label}}" + "".join(f"{v:>{width}}" for v in vals) for k, vals in rows]
    airborne = (~feet["L"] & ~feet["R"]).mean()
    dur = len(seg) / FPS
    path = path_length(seg[:, PELVIS, :2])
    lines.append(
        "* above a floor estimate (2nd percentile of the lowest foot joint over the whole take). "
        "Wrist levels are n/a when the trunk is tilted more than "
        f"{UPRIGHT_TILT_DEG} deg (not upright). Directions are the actor's own (left = actor's left).")
    lines.append(
        "posture: from pelvis height relative to this body's standing pelvis height, trunk tilt and knee "
        "and ankle positions. sit-floor = sitting on the floor; sit-seat = sitting on a seat (the body "
        "would tip back without one; the seat is not in the data); squat/seat = a squat or a low stool "
        "with the feet tucked under (cannot tell which); crouching = low crouch at floor level. "
        "hands on floor: the hand is low, still and away from the own legs (resting on the floor or a "
        "low surface such as a mat). Both are rule-based estimates; trust the images if they disagree.")
    lines.append(
        f"whole clip: {dur:.1f} s, pelvis path {path:.1f} m at 5 Hz (mean {path / dur:.2f} m/s), "
        f"net {root[-1] @ fwd0:+.1f} m forward {root[-1] @ left0:+.1f} m left, turn {heading[-1]:+.0f} deg "
        f"(heading range {heading.min():+.0f} to {heading.max():+.0f}), upright {upright.mean():.0%} of frames, "
        f"no foot on ground {airborne:.0%} of frames. Standing pelvis height for this body is about "
        f"{standing_pelvis_height(motion['betas'], model_path):.2f} m.")
    for side in ("left", "right"):
        w = seg[:, WRIST[side]]
        lines.append(f"{side} wrist: max height {w[:, 2].max() - floor:.2f} m above floor, "
                     f"direction reversals >= 8 cm (relative to pelvis): {reversals(w - seg[:, PELVIS])}")
    lines += hlines
    near = []
    for name, mask in (("hands together", np.linalg.norm(seg[:, L_WRIST] - seg[:, R_WRIST], axis=1) < 0.15),
                       ("left hand near head", np.linalg.norm(seg[:, L_WRIST] - seg[:, HEAD], axis=1) < 0.2),
                       ("right hand near head", np.linalg.norm(seg[:, R_WRIST] - seg[:, HEAD], axis=1) < 0.2)):
        spans = intervals(mask)
        if spans:
            near.append(f"{name} " + ", ".join(f"{a / FPS:.1f}-{b / FPS:.1f} s" for a, b in spans))
    lines.append("contacts: " + ("; ".join(near) if near else "none detected"))
    runs = label_runs(facts["posture"], HAND_FLOOR["min_frames"])
    lines.append("posture over the clip: " + ("; ".join(f"{k} {a / FPS:.1f}-{b / FPS:.1f} s" for k, a, b in runs)
                                              or "changing throughout"))
    on = [f"{side} hand {spans_text(sp)}" for side in ("left", "right")
          if (sp := intervals(facts["hand_floor"][side], HAND_FLOOR["min_frames"]))]
    lines.append("hand resting on the floor or a low surface: " + ("; ".join(on) if on else "none detected"))
    keep = {"Victory", "Point(up)", "Thumb_Up", "Thumb_Down"}
    events = [e for e in gesture_hints(motion, start, end, frames) if e[1] in keep]
    text = "; ".join(f"{side} {name} {t0:.1f}-{t1:.1f} s" + (f" (images {a}-{b})" if a is not None else "")
                     for side, name, t0, t1, a, b in events) or "none"
    lines.append("hand gesture hints (rule-based estimate of V sign, pointing and thumbs up/down only; "
                 f"trust the images if they disagree): {text}")
    return "\n".join(lines)
