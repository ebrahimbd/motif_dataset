"""Classify hand gestures from SMPL-X rotations and joint positions."""

import numpy as np


GESTURES = ["Closed_Fist", "Open_Palm", "Pointing_Up", "Thumb_Up", "Thumb_Down", "Victory", "ILoveYou"]
# SMPL-X hand pose order: index, middle, pinky, ring, thumb (3 joints each).
IDX, MID, PNK, RNG, THB = range(5)
WRIST = {"left": 20, "right": 21}
HAND0 = {"left": 25, "right": 40}          # first hand joint; finger f joint k = HAND0 + 3f + k
EXT, AMB, CURL = 1, 0, -1

DEFAULTS = dict(
    curl_ext=60.0,       # deg, finger extended below this summed curl
    curl_curl=120.0,     # deg, finger curled above this
    thumb_out=0.62,      # palm lengths: thumb tip offset to the index side of the hand above this = out
    thumb_tuck=0.45,     # ... below this and, along the fingers, below thumb_tuck_along = tucked
    thumb_tuck_along=0.65,
    thumb_perp=0.25,     # thumb out also needs cos(thumb direction, wrist->middle knuckle) below this
    up_cos=0.7,          # direction counts as up if its z component >= this (45 deg cone)
    min_frames=15,
    max_gap=3,
)


def joint(side, finger, k):
    return HAND0[side] + 3 * finger + k


def finger_curl(hand_pose):
    """(T,45) axis-angle -> (T,5) summed joint rotation angle per finger, degrees."""
    angles = np.linalg.norm(hand_pose.reshape(len(hand_pose), 15, 3), axis=2)
    return np.degrees(angles.reshape(-1, 5, 3).sum(2))


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def hand_features(motion, side):
    """Per-frame features for one hand of a loaded npz (dict of arrays)."""
    j = motion["joints"]
    curl = finger_curl(motion[f"{side}_hand_pose"])
    wrist = j[:, WRIST[side]]
    palm = np.linalg.norm(j[:, joint(side, MID, 0)] - wrist, axis=1)
    t2, t3 = j[:, joint(side, THB, 1)], j[:, joint(side, THB, 2)]
    thumb_tip = t3 + 0.9 * (t3 - t2)                          # no fingertip joints in SMPL-X
    along = unit(j[:, joint(side, MID, 0)] - wrist)           # wrist -> middle knuckle
    radial = j[:, joint(side, IDX, 0)] - j[:, joint(side, PNK, 0)]
    radial = unit(radial - (radial * along).sum(1, keepdims=True) * along)   # pinky -> index side
    rel = (thumb_tip - wrist) / np.maximum(palm[:, None], 1e-9)
    index_dir = unit(j[:, joint(side, IDX, 2)] - j[:, joint(side, IDX, 0)])
    thumb_dir = unit(thumb_tip - j[:, joint(side, THB, 0)])
    return {"curl": curl, "thumb_radial": (rel * radial).sum(1), "thumb_along": (rel * along).sum(1),
            "thumb_dir_along": (thumb_dir * along).sum(1),
            "index_z": index_dir[:, 2], "thumb_z": thumb_dir[:, 2]}


def finger_states(feat, p):
    curl = feat["curl"]
    s = np.full(curl.shape, AMB, np.int8)
    s[curl < p["curl_ext"]] = EXT
    s[curl > p["curl_curl"]] = CURL
    radial, along = feat["thumb_radial"], feat["thumb_along"]
    s[:, THB] = AMB                                                       # beside the index
    out = (radial >= p["thumb_out"]) & (feat["thumb_dir_along"] < p["thumb_perp"])
    s[out, THB] = EXT                                     # out to the side, across the finger axis
    s[(radial < p["thumb_tuck"]) & (along < p["thumb_tuck_along"]), THB] = CURL   # over the palm
    return s


def classify(feat, p):
    """Per-frame gesture index into GESTURES, or -1 for other."""
    s = finger_states(feat, p)
    i, m, r, k, t = (s[:, f] for f in (IDX, MID, RNG, PNK, THB))
    spread = feat["thumb_radial"] >= p["thumb_out"]          # out to the side in any direction
    ext, cur = (lambda x: x == EXT), (lambda x: x == CURL)
    four_curled = cur(i) & cur(m) & cur(r) & cur(k)
    up, down = feat["index_z"] >= p["up_cos"], feat["thumb_z"]
    rules = [
        four_curled & ~ext(t),                                              # Closed_Fist
        ext(i) & ext(m) & ext(r) & ext(k) & ~cur(t),                        # Open_Palm
        ext(i) & cur(m) & cur(r) & cur(k) & ~spread & up,                   # Pointing_Up
        four_curled & ext(t) & (down >= p["up_cos"]),                       # Thumb_Up
        four_curled & ext(t) & (down <= -p["up_cos"]),                      # Thumb_Down
        ext(i) & ext(m) & cur(r) & cur(k) & ~spread,                        # Victory
        ext(t) & ext(i) & ext(k) & cur(m) & cur(r),                         # ILoveYou
    ]
    out = np.full(len(i), -1, np.int8)
    for g, rule in enumerate(rules):
        out[(out == -1) & rule] = g
    return out


def runs(labels, min_frames, max_gap):
    """Events [(gesture, start, end)] of labels held >= min_frames, bridging short gaps."""
    events = []
    for g in range(len(GESTURES)):
        on = np.flatnonzero(labels == g)
        if not len(on):
            continue
        breaks = np.flatnonzero(np.diff(on) > max_gap + 1)
        starts = np.r_[on[0], on[breaks + 1]]
        ends = np.r_[on[breaks], on[-1]] + 1
        events += [(g, int(a), int(b)) for a, b in zip(starts, ends) if b - a >= min_frames]
    return sorted(events, key=lambda e: e[1])
