"""Validate the observation and three-caption outputs used in the paper."""
import re

from . import clip_tokens
SIDES = ("left", "right")

SHAPE_WORDS = {"Closed_Fist": r"\bfists?\b", "Open_Palm": r"\bopen (palm|hand)s?\b|\bpalms? open\b",
               "Victory": r"\bv[- ]?sign|\bpeace sign|\bvictory", "Point": r"\bpoint(s|ing)?\b",
               "Thumb_Up": r"\bthumbs?[- ]up\b", "Thumb_Down": r"\bthumbs?[- ]down\b"}

def hand_sides(text):
    """Sides a hand phrase refers to: {'left'}, {'right'}, both, or {'unspecified'} if a hand is
    mentioned without a side; set() if no hand is mentioned."""
    t = text.lower()
    part = r"(hand|fist|palm|thumb|index|fingers?|arm|wrist)s?\b"
    sides = {s for s in SIDES if re.search(rf"\b{s}(-hand(ed)?)?(\s+[a-z-]+){{0,2}}?\s+{part}", t)
             or re.search(rf"(?<!to )(?<!toward )(?<!towards )\bthe {s}\b(?!\s+side)", t)}
    if not sides and re.search(r"\b(both|two|each)\b|\b(hands|palms|fists|arms)\b", t):
        sides = set(SIDES)
    if not sides and (re.search(r"\b(hand|fingers?|thumb|palm|fist)\b", t)
                      or any(re.search(p, t) for p in SHAPE_WORDS.values())):
        sides = {"unspecified"}
    return sides

def observation_hands(obs):
    """{side: {'salient': bool, 'shapes': set}} over all phases of a stage-1 output."""
    out = {s: {"salient": False, "shapes": set()} for s in SIDES}
    for ph in obs.get("phases", []):
        for s in SIDES:
            h = ph[f"{s}_hand"]
            out[s]["salient"] |= bool(h["salient"])
            out[s]["shapes"].add(h["shape"])
    return out

def check_observation(obs, n_images):
    errors, warnings = [], []
    phases = obs.get("phases") or []
    if not phases:
        errors.append("no phases")
    prev = -1
    for i, ph in enumerate(phases):
        im = ph["images"]
        if len(im) != 2 or not 0 <= im[0] <= im[1] < n_images:
            errors.append(f"phase {i}: images {im} not [first, last] within 0..{n_images - 1}")
            continue
        if im[0] != prev + 1 and im[0] != prev:
            warnings.append(f"phase {i}: images {im} leave a gap or go back after {prev}")
        prev = im[1]
        for s in SIDES:
            h = ph[f"{s}_hand"]
            if (h["shape"] == "Point") != (h["point_direction"] != "none"):
                warnings.append(f"phase {i} {s}: shape {h['shape']} with point_direction {h['point_direction']}")
    if phases and prev != n_images - 1:
        warnings.append(f"phases end at image {prev}, not {n_images - 1}")
    if not obs.get("overall", "").strip():
        errors.append("empty overall")
    return errors, warnings

WORD_SLACK = 3

CAP2 = ("caption 1 (short)", "caption 2 (long)")

NEGATION = re.compile(r"\b(without|not|never|no|nor|neither|none)\b|n't\b", re.IGNORECASE)

GENDERED = re.compile(r"\b(he|she|him|her|his|hers|himself|herself|man|woman|men|women|boy|girl|guy|lady|"
                      r"male|female)\b", re.IGNORECASE)

def name_leaks(text, take):
    """Ways the caption copies the take name: verbatim name, underscore or digit."""
    out = []
    if "_" in text:
        out.append("underscore")
    if re.search(r"\d", text):
        out.append("digit")
    # a plain word name ("walk") may appear naturally; a coded or compound one ("SitSurprise") may not
    if take and take.lower() in text.lower() and re.search(r"[_\d-]|[a-z][A-Z]", take):
        out.append(f"take name {take!r} copied")
    return out

def check_hand_text(i, c, hands, errors, warnings):
    """Check hand descriptions against the observation for a caption."""
    label = i if isinstance(i, str) else f"caption {i}"
    ht = c["hand_text"].strip()
    if not ht:
        return
    text = c["text"]
    sides = hand_sides(ht)
    if "unspecified" in sides:
        errors.append(f"{label}: hand_text does not say which hand: {ht!r}")
    for s in sides - {"unspecified"}:
        if not hands[s]["salient"]:
            errors.append(f"{label}: hand_text mentions the {s} hand, which stage 1 did not mark salient")
    named = {sh for sh, pat in SHAPE_WORDS.items() if re.search(pat, ht.lower())}
    known = set().union(*(hands[s]["shapes"] for s in sides - {"unspecified"})) if sides - {"unspecified"} else set()
    for sh in named - known:
        warnings.append(f"{label}: hand_text names {sh}, not a stage-1 shape of that hand")
    if ht.lower().rstrip(".") not in text.lower() and not sides <= hand_sides(text):
        warnings.append(f"{label}: text does not contain the hand part")

STYLE = "[style] "

GESTURE_WORDS = re.compile(r"\b(wav(e|es|ing)|clap\w*|snap\w*|fists?|open palms?|thumbs?[- ](up|down)|v[- ]?sign|"
                           r"peace sign|point(s|ing|ed)|salut\w*)\b", re.IGNORECASE)

SIDE_HAND = re.compile(r"\b(left|right)(-hand(ed)?)?(\s+[a-z-]+){0,2}?\s+(hand|fist|palm|thumb|index|fingers?)s?\b"
                       r"(?!\s+(on|against|rest(s|ing)?|hang(s|ing)?|stays?|braced|planted|flat|pressed)\b)", re.IGNORECASE)

FLOOR_POSTURE_WORDS = re.compile(r"\b(floor|ground|mat|sit(s|ting)?|sat|seated|kneel\w*|knelt|lying|lies|lie|lay(s|ing)?|"
                                 r"crouch\w*|squat\w*|roll\w*|crawl\w*)\b", re.IGNORECASE)

SEAT_WORDS = re.compile(r"\b(sit(s|ting)?|sat|seated|seat|chair|bench|stool|sofa|couch)\b", re.IGNORECASE)

FLOOR_POSTURES = ("lying", "sit-floor", "kneeling", "crouching")

FLOOR_SHARE = 0.5

SEAT_SHARE = 0.5

TEXT_SHAPE_WORDS = {**SHAPE_WORDS, "Point": r"\bpoint(s|ing|ed)\b|\bpoint (at|to|toward|towards|up|upward|down|forward)\b"}

def gesture_sides(text):
    """Sides named with a hand word in a caption that mentions a gesture or a named shape; set() otherwise."""
    t = text.lower()
    if not (GESTURE_WORDS.search(t) or any(re.search(p, t) for p in TEXT_SHAPE_WORDS.values())):
        return set()
    return {m.group(1) for m in SIDE_HAND.finditer(t)}

CAP3 = "caption 3 (plain)"

CAP_NAMES = (*CAP2, CAP3)


OPENING_WORDS = 4

def opening(text):
    return " ".join(re.findall(r"[a-z']+", text.lower())[:OPENING_WORDS])

CAPTION_TOKEN_LIMITS = (25, 50, 30)

CAPTION_WORD_TARGETS = ((8, 15), (15, 25), (6, 15))

PERFORM_DANCE = re.compile(r"^\s*a person\s+(danc|performs?\s+(a|an|the|some)?\s*(\w+\s+){0,2}?dance)", re.IGNORECASE)

def check_captions(out, obs, take="", support=None):
    """Stage-2 checks. Hard errors (retry, then fail): count != 3, empty text, CLIP length (25 / 50 / 30),
    negation, gendered words, take-name copy, hand laterality and salience against stage 1 (hand_text and a
    sided gesture in text). Style error: a caption starting with 'A person dances'. Everything else is a
    warning: word counts, no 'A person' start, posture at floor level or on a seat missing, same first four
    words in two captions."""
    errors, warnings = [], []
    caps = out.get("captions") or []
    if len(caps) != 3:
        return [f"{len(caps)} captions, want exactly 3"], warnings
    hands = observation_hands(obs)
    share = (support or {}).get("posture_share", {})
    floor = sum(share.get(k, 0) for k in FLOOR_POSTURES)
    seat = share.get("sit-seat", 0)
    for i, c in enumerate(caps):
        label, text = CAP_NAMES[i], c["text"].strip()
        if not text:
            errors.append(f"{label}: empty text")
            continue
        n = clip_tokens.count(text)
        if n > CAPTION_TOKEN_LIMITS[i]:
            errors.append(f"{label}: {n} CLIP tokens > {CAPTION_TOKEN_LIMITS[i]}")
        lo, hi = CAPTION_WORD_TARGETS[i]
        if not lo - WORD_SLACK <= len(text.split()) <= hi + WORD_SLACK:
            warnings.append(f"{label}: {len(text.split())} words, target {lo}-{hi}")
        neg = sorted({m.group(0).lower() for m in NEGATION.finditer(text)})
        if neg:
            errors.append(f"{label}: negation ({', '.join(neg)}); describe what happens instead")
        gen = GENDERED.findall(text)
        if gen:
            errors.append(f"{label}: gendered word(s) {sorted({g.lower() for g in gen})}; use 'a person' / 'they'")
        for leak in name_leaks(text, take):
            errors.append(f"{label}: {leak}; paraphrase the take name in plain words")
        if PERFORM_DANCE.match(text):
            errors.append(f"{STYLE}{label}: starts with 'A person dances' or 'performs a dance'; "
                          "make a concrete move the main verb")
        if not text.startswith("A person"):
            warnings.append(f"{label}: does not start with 'A person'")
        for s in sorted(gesture_sides(text)):
            if not hands[s]["salient"]:
                errors.append(f"{label}: text gives a {s}-hand gesture, but stage 1 did not mark the {s} hand salient")
        check_hand_text(label, c, hands, errors, warnings)
        if floor >= FLOOR_SHARE and not FLOOR_POSTURE_WORDS.search(text):
            warnings.append(f"{label}: the posture (at floor level for {floor:.0%} of the clip) is missing")
        if seat >= SEAT_SHARE and not SEAT_WORDS.search(text):
            warnings.append(f"{label}: sitting (on a seat for {seat:.0%} of the clip) is missing")
    texts = [c["text"].strip() for c in caps]
    for i in range(3):
        for j in range(i + 1, 3):
            if texts[i] and opening(texts[i]) == opening(texts[j]):
                warnings.append(f"{CAP_NAMES[i]} and {CAP_NAMES[j]} both begin with '{opening(texts[i])}'")
    return errors, warnings

def split_errors(errors):
    """(hard, style) errors; style ones without the prefix."""
    return ([e for e in errors if not e.startswith(STYLE)], [e[len(STYLE):] for e in errors if e.startswith(STYLE)])
