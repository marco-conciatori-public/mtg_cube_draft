# Design

Agreed architecture and the reasoning behind it. This document is the "why". It
should change rarely. For "what's next and where are we", see [PLAN.md](PLAN.md).

## 1. Goal

The Yahboom RDK X3 robot acts as one player in a Magic: the Gathering **Cube**
draft (a singleton pool of ~600 cards, one copy each).

Loop, from the robot's point of view:

1. Humans lay a pack (15 cards at the start of a pack, decreasing by one per
   pick) face-up on a mat in front of the robot. **No card overlaps another**
   (decided 2026-12-13): Marco lays every pack out himself, so a half-covered
   card is a case the recogniser is not asked to handle, and the scoring
   leaves the one in the 0.7 photographs out.
2. A human presses a button to signal "look and choose".
3. The robot recognises every card on the mat.
4. The robot picks one, using its pool and the draft state as context.
5. The robot shows its pick on the touch panel, and says it out loud once that
   card's name has been recorded.
6. Humans move the physical cards. The robot never touches a card.

Non-goals: the robot does not shuffle, deal, pass, or build a deck. It only
observes a pack and names a pick.

## 2. Recognition approach

**Perceptual hashing against a database built from the cube's own card images,
with the hash itself finding each card's exact pose.** No neural network. The
first design found card outlines and hashed what was inside them; 0.8 replaced
that, for reasons in [2.5](#25-why-the-hash-finds-the-pose-08).

Pipeline, run on the photo **shrunk to half** of the camera's 2592x1944
(`processing_scale`), since 0.10 found that recognises as many cards and finds
the markers in dimmer light ([13](#13-open-questions)):

1. Locate the mat via its ArUco corner markers, compute the image-to-mat
   homography, and rectify to a flat top-down view. Everything outside the mat
   is discarded. **Only the four ids the geometry artifact names are accepted:**
   a card's art decodes as some other valid `DICT_4X4_50` id often enough to
   have happened twice while aiming for 0.7 (ids 17 and 37, at both resolutions
   tried), so "four markers were found" is never the same question as "the mat
   was found". The phantom flickers in and out from frame to frame while the
   mat's own four sit still, which is what a decode on the edge of the error
   correction looks like, and is also what a multi-frame capture could vote out
   if it ever had to. The case that would actually hurt is a phantom landing on
   one of the four ids the mat uses, roughly a one in twelve chance per phantom
   if they fall anywhere among the 50. **A duplicated id therefore counts as not
   found**: one of the two is a card, and nothing in the picture says which.
   **At least three of the four are required.** Two adjacent markers fix the
   near edge of the mat well and extrapolate badly across the rest. The
   homography is fitted to all sixteen corners, refined to sub-pixel.
2. **Find the card faces, roughly** (`runtime/card_finder.py`). On a flat view
   of the mat at 4 px/mm, the field's colour is modelled as a smooth quadratic
   surface in Lab, fitted to the most common colour, so a lamp's fall-off is
   not mistaken for a card. Whatever differs from it by more than 20 is face.
   Blobs become **seeds**, a centre and an angle good to a few millimetres:
   one per whole face; a ring of seeds at the edges and corners of a card for a
   partial face (dark art, glare), which also puts a card flush with each end
   of a blob wider than a card but with the area of only one (two neighbouring
   faces thinned by glare, found in 1.1); one per card for faces merged together,
   split by k-means, with each part's angle read from the direction of the
   edges inside it.
3. **Search around each seed for the exact pose** (`runtime/card_matcher.py`).
   Cut the card window out of the photograph at every pose of a grid around the
   seed, both ways up: the 63 x 88 mm card, less the database's
   `inset_fraction` on every side. Hash them all in one batch (pHash, 16x16 =
   256 bits) and keep the pose nearest to any database image. The grid is
   7 x 7 shifts of 1.5 mm by 5 turns of 1.5 degrees; then two finer 3 x 3 x 3
   stages, down to 0.4 mm and 0.4 degrees. A seed that finds nothing gets a
   wider grid: 11 x 11 shifts of 2.4 mm by 5 turns of 3 degrees.
4. **Accept or reject.** Accepted when the best distance is at most 68 bits
   **and** the nearest image of a *different* card is at least 18 bits further
   (the margin), both set by 0.10 ([2.5](#25-why-the-hash-finds-the-pose-08)).
   Otherwise the card is **rejected** rather than guessed, and reported with its
   best guess and its position.
5. **Explain away.** An accepted card is erased from the face mask and the
   blobs are found again, so the rest of a merged blob gets seeds of its own.
   Repeat until a pass accepts nothing. A cube holds one copy of each card, so
   a name accepted twice is kept once, the closer match.

   What was rejected on the way counts as a card not read only if at most half
   of it lies on the cards read, **all of them together**. Two cards whose faces
   run into one blob leave a guess across both, before either is read: at the
   robot one had 49% of itself on one card and 38% on the other, so judged card
   by card it stood as a 13th on a mat of 12, and the draft, which places a pack
   by its count, lost a pick (2026-12-21). No card overlaps another on the mat,
   so there is room between the two cases: the cards truly unread in the 0.7
   photographs had at most 20% of themselves on others.

### 2.1 Why not a fine-tuned object detector

Rejected. The blocker is the retraining treadmill: cube lists change often, and
every swap would mean regenerating synthetic data and retraining a 600-class
model. With hashing, a cube update is one run of the database builder. Secondary
problems: exactly one real sample per class; 600-way fine-grained discrimination
between objects identical in shape, differing only in a small art region, is a
poor fit for a detector head at detection resolution; and the target boards are
slow.

### 2.2 Why not OCR as the primary recogniser

Rejected as primary, kept as a fallback. Resolution kills it at the wide shot.
Fifteen cards on an A3 mat at 1080p gives ~4.6 px/mm. Card title cap-height is
~2.5mm, so ~12px, where Tesseract wants 20 to 30px. The art box is ~52mm wide,
so ~240px, far more than pHash needs. The wide shot has ample signal for hashing
and not enough for OCR. OCR also degrades on foils, glare, and old card frames
in a way art hashing mostly does not.

**Kept as a fallback:** when a card's hash margin is below threshold, the arm
camera can move in for a close-up of that one card and OCR its title line. At
close range OCR's resolution problem disappears.

**Out of reach from the table's edge** (found 2026-12-20). The close-up was
planned with the robot at the mat. Since the box went
([4](#4-physical-setup)) the robot stands at the table's edge: the mat's near
edge is about 35 cm in front of the arm's shoulder and the whole arm is 24 cm
long, so the camera cannot get over the mat at all, only about 9 cm closer to a
card, with the shoulder at its stop and the arm held out flat. On the arm model
of [6](#6-glare-handling), the title's capitals (2.5 mm) as close as the
camera gets while still pointing at the card:

| Card | From pose A | Closest look | Capitals, in pixels, from A and from closest |
|---|---|---|---|
| Near row | 44 cm | 27 cm | 9, 13.5 |
| Middle row | 50 cm | 36 cm | 7, 9 |
| Far row | 57 cm | 46 cm | 5, 6.5 |

counted at the detail the frame really has: its rows are stretched by about a
third ([4](#4-physical-setup)), which adds pixels but no detail. Tesseract
wants 20 to 30. A neural text recogniser reads smaller text, but on the Jetson
it would have to be one that OpenCV runs on its own. So OCR is borderline on
the near row and out of the question on the far one: the close-up would need
the robot at the mat. Nor does it get around glare ([6](#6-glare-handling)).
PLAN 1.8 is now the pulled-back second look of [6](#6-glare-handling) instead.

### 2.3 What makes this easier than a general card scanner

Three properties of the problem, all of which the design exploits:

- **Only the name matters, not the printing.** The database is keyed by hash
  with the **oracle name** as the value, many-to-one. Confusing two printings of
  Lightning Bolt is a non-error.
- **The answer space is closed at ~600 names.** Any match resolving to a name
  outside the cube is rejected. This absorbs most of the accuracy cost of having
  many rows per name.
- **Singleton constraints.** A card the robot has already drafted cannot
  reappear, and no card appears twice within one pack. First planned as hard
  filters on the match; built as checks instead (3.3,
  [9](#9-draft-state)), since a conflict proves a misread but not on which
  side, and a filter would turn a misread into another one silently.

### 2.4 Plan B if pHash fails the phase 0 gate

Not a neural network over 600 classes. The right fallback is a **learned art
embedding**: a small CNN trained once for generic "is this the same card art",
producing a vector per card, matched by nearest neighbour exactly like the hash.

The distinction from the rejected option 1 matters. A 600-class classifier is
cube-specific and needs retraining whenever the list changes. An embedding model
is **cube-independent**: it is trained once, and adding a card means computing
one more vector. That preserves the property that made hashing attractive, while
being far more robust than pHash to glare, perspective, and print variation.

The robot has a **Google Coral USB Accelerator**, currently on the RDK X3. It is
useless for the pHash pipeline, which has no neural network in it at all, but it
is exactly the hardware this fallback would want: quantized int8 TFLite
inference at speeds the RDK X3's CPU could not reach. Treat it as insurance that
already exists rather than a reason to change the primary plan.

**Since December 2026 the Coral is unused**: the robot's YOLO moved to the RDK
X3's own accelerator, its BPU (yolov8s at 640x480 in about 210 ms a frame;
`vision/bpu_detector.py` in the RDK X3 repo, models converted with Horizon's
OpenExplorer toolchain). For this project the Coral is the better fit of the
two, if a network is ever needed: it is USB, so it can move to the Jetson,
where the camera and the recognition are, while the BPU would need the frames
sent over to the RDK X3. Phase 0 passed without this plan, so neither is needed
for recognising cards; speed is the only place one could come in
([2.5](#25-why-the-hash-finds-the-pose-08), the cost).

Order of preference if phase 0 disappoints: tune thresholds and lighting first,
then the OCR close-up fallback ([2.2](#22-why-not-ocr-as-the-primary-recogniser)),
then keypoint matching (ORB/SIFT), and only then the embedding model. Each step
is more work than the last.

### 2.5 Why the hash finds the pose (0.8)

The first design found each card's outline, warped the quad flat, cropped a
fixed inset and hashed it once. The 0.7 photographs ruled out both halves of
that.

**There is no outline to find.** The printed dark field photographs at grey 94
to 113 (Lab L about 109) under the desk lamp, and a black sleeve comes out the
same or brighter, 113 to 125, from its sheen. The sleeve's edge is a thin dotted
dark line and nothing more. Each attempt failed on that: adaptive thresholds and
gradient edges locked onto the frames *inside* the cards; a black-hat filter for
the dark line peaked at only 3.6 times its median; a texture mask let those
same lines bridge neighbouring cards (48 of 191). The face inside the border
does stand out, which is what step 2 uses.

**An outline would not be precise enough anyway.** Measured on photo_001 by
moving the crop off the best pose: 1 mm costs 10 to 15 bits of 256, 2 mm about
40, and from 3 mm the distance is as large as to any other card; a degree of
rotation costs 5 to 15. A card shifts up to 1.5 mm inside its sleeve, and its
black border is 2.5 to 3.4 mm at the sides but 3 to 6.3 mm at the bottom across
the database's printings, so even a perfect sleeve outline puts the window a
millimetre or two off. Hashing the 66 x 91 sleeve window instead of the 63 x 88
card added another 20 to 30 bits.

So the outline only has to be rough, and the hash finds the pose: near the true
one the distance to the right card falls steeply, away from it every card is
equally far. The search costs a few hundred crops per card, made affordable by
hashing them as one batch (two matrix products, bit-identical to the single
hash, tested) and by taking only the nearest row while searching
(`cv2.batchDistance` with `K=1`, 4.6 ms for 500 crops against 2083 rows, five
times quicker than the full distance matrix).

Because the window is now cut at the card's own pose, the inset crop takes the
same share of card off both sides, which the sleeve-sized crop never did
([5](#5-sleeves)).

**Progression on the 191 card sightings of the 0.7 session**, all against the
full 2083-image database:

| Approach | Recognised | Wrong |
|---|---|---|
| Colour blobs, one fixed-size crop each | 107 | 0 |
| Outline search (gradients, black-hat) | 4 to 9 of 30 tried | |
| Texture mask | 48 | 0 |
| Face blobs, centre seeds, pose search | 138 | 0 |
| Plus partial-face and merged-blob seeds, explain-away (shipped) | **166** | **0** |

The 25 misses are photo_002 (15 cards; mat not found, two markers, also the dim
photo), Mana Leak under Burst Lightning in layout 2 (photos 005 to 007), the
glare cards of photos 006, 007 and 013, and Dark Ritual at the right edge under
the lamp in 006 and 007. Correct cards came in at a median of 24 bits and at
most 58, with margins of 22 or more. The best guesses that were wrong sat at 74
bits or more, rejected by the distance threshold, though one had a margin of 20;
so at these thresholds the distance does the rejecting and the margin is the
second line, for a card the database does not hold. Scoring proper, with the
three photos kept apart from the gate, is 0.9's.

**Hash size and inset, settled by 0.10: 16 x 16 and 4%, as they were.** Each
was rebuilt and scored on the gate photos at full size. At 12 x 12 (144 bits)
the hash told cards apart too poorly: 142 of 155 at thresholds scaled to the
bits, and 14 wrong; even the best thresholds with nothing wrong reached only
142. At 24 x 24 (576 bits) it was no better, 152 at its best thresholds, and
twice as slow. The inset at 2%, 6% and 8% gave 150, 151 and 152 against 152 at
4%, and at 2% one card in the photos kept apart came out wrong.

**Thresholds, settled by 0.10 at half size: 68 bits and a margin of 18.** Correct
cards came in at 66 bits at most with margins of 20 or more, and wrong best
guesses at 72 or more with margins of 12 at most. The distance gap is narrow,
which is why both rules stay: a wrong guess would need to pass both. A margin
of 16 traded one glare card found for another lost. All of it was tuned on the
same 155 cards it is judged on, 30 distinct; the enrollment pass is the first
test on the whole cube.

**Rejected on the way:** an 8 x 8 sub-hash as a cheap first filter. At 64 bits
the nearest *other* card is only 10 to 15 bits away, so it cannot shortlist
anything.

**Cost, measured on the Jetson by 1.1.** A full pack of 15 cards in good light
takes **8 to 13 s**, 12 cards 2.5 s, and the glare photo 34 s; the 20 photos of
0.7 take 161 s in all, 3.9 times the PC's 42 s on the same OpenCV. (The RDK X3
took 559 s, 3.8 times the Jetson's 146 s from before the fix below.) The cost
is the number of searches, about a quarter of a second each on the Jetson: a
pack whose cards each get one, as in photos 008 and 009, is quick, and the slow
ones are where merged blobs and glare made it 2 to 4 per card. That misses the "few seconds" PLAN's risk list
budgets for a pick, and Marco judged it fine: humans take longer than that over
a full pack. So the levers wait, cheapest first:

- Batch the per-pose geometry. Each search computes the corners and the
  perspective transform of about 140 poses one at a time, in Python; on the
  Jetson that is a fifth of the time.
- Fewer searches per card: better splits of merged blobs, a smaller first grid,
  the two orientations decided once per card rather than per search.
- The Jetson's four cores: the searches of one pass are independent.
- A learned detector for card outlines, so that every card gets one exact
  seed. It needs a network, and is the only lever where an accelerator could
  help ([2.4](#24-plan-b-if-phash-fails-the-phase-0-gate)); the others cost far
  less.

**OpenCV 4 and 5 recognise differently.** 1.1 found the PC on OpenCV 4.13 and
the Jetson on 5.1 disagreeing on one gate photo: the same seeds, angles a
degree apart, and two cards found by one and missed by the other. That one was
fixed (the ring above), and since then the two give the same cards on every
photo, but a pipeline this sensitive is tested on the version it runs on: the
PC moved to OpenCV 5 ([11](#11-tooling-and-python-versions)).

## 3. Card variants and proxies

Variants are not a classification problem here, they are just extra rows. About
600 names times ~5 arts each is ~3000 rows, and nearest-neighbour over 3000
256-bit hashes is microseconds.

- **Default: include every distinct art** for each of the cube's oracle IDs
  (Scryfall's "Unique Artwork" bulk file, or `unique=art` on the search API).
  If the CubeCobra list happens to carry correct per-card printing IDs, one row
  per card would suffice, but relying on that is how you get a surprise on
  draft night.
- **Double-faced cards:** include front faces, and back faces too since they
  are free, in case one is laid down wrong.
- **Proxies.** This cube uses professionally printed proxies that reproduce the
  official card face. Those should hash fine: pHash runs on a DCT of the
  greyscale image, so it is robust to the colour and gamma shifts that proxy
  printing introduces, and lower print sharpness is irrelevant at 16x16. The
  case that genuinely breaks is a proxy using **custom or alt art that never
  appeared on a real printing**. Nothing derived from Scryfall can match that.

### 3.1 Enrollment pass

The escape hatch that turns "very likely" into "known". Once, before the first
draft: lay the whole cube out in batches of 30 to 40 on the mat, scan each
batch, and have the system report **only the cards it could not match**. Those
get labelled by hand and added as rows.

For a 600 cube that is ~15 to 20 batches, call it 20 minutes. It catches custom
art, validates the whole database in advance, captures the cards as they
actually look in these sleeves under this lighting, and doubles as a full
end-to-end system test.

### 3.2 Building the database: four steps, not one

Getting from "a cube exists on CubeCobra" to "a folder of card images" is one
command in principle. It is four scripts here, and the seams are deliberate.

**Download, ingest, and fetch are separate** because only the first and last
need a network. Ingestion parses an export into the normalized card list, and
keeping it offline is what makes it instant, reproducible, and testable from a
string rather than from a fixture server. The moment a download is folded into
it, every test of the parser needs a network or a mock of one.

**Provenance is carried, not assumed.** The cube list rotates: 123 of the MTGO
Vintage Cube's 540 cards changed between December 2024 and August 2026. A hash
database built from a stale list does not fail loudly, it confidently matches a
card that is no longer in the cube, which is the worst failure mode available
here ([2](#2-recognition-approach) is built around wrong matches being worse
than rejections). So the fetcher records the URL, the time and a digest of the
bytes; ingestion recomputes the digest from what it actually read, rather than
trusting the record, so a hand-edited export still shows up; and the image
catalogue carries all of it forward. "Was this database built from the list on
the table" is then answerable at any point in the chain.

**Images are named by Scryfall id, never by card name.** The earlier
`mtg_cube_recognition` project keyed its cache on the name and silently lost
`Life // Death` to the Windows filename rules, while three accented names
reached disk with their accents stripped, where a later lookup by name no
longer found them. The name lives in the catalogue, which is also what spares
the hash builder from inferring a card from a file name.

**The fetch is resumable rather than transactional.** It is thousands of
requests over several minutes, so a failure part way through is normal, not
exceptional. Everything that worked is written before anything is raised, a
rerun costs no requests for cards already resolved, and an empty file does not
count as cached, because an interrupted write is precisely how a card would
otherwise go missing from the database without anyone noticing.

### 3.3 The normalization contract

A perceptual hash only matches when both sides framed the picture the same way.
That makes the normalization step a **contract between the database and the
robot**, not an implementation detail of either, and the design follows from
treating it as one.

- Normalization lives in `runtime/card_image.py`, **one function in one place**,
  used by the builder and by the detector. Two functions that merely looked
  alike would drift, and the symptom would be every card being rejected with no
  error to explain it.
- The hash **refuses** an image whose size does not match its `hash_size`
  instead of quietly resizing it, since a silent resize is exactly how the two
  sides would come to disagree.
- The artifact **stores the `hash_size` and `inset_fraction` it was built with**,
  so the robot can check rather than assume. This is the reason the database is
  a small container rather than a bare array of hashes.
- **Amended by 0.8:** the photographed side cannot call the one function,
  because its crop is a rotated quad in the photograph, which an upright crop
  cannot express. The matcher warps the same window straight out of the
  photograph instead (card less `inset_fraction` per side, greyscale, the same
  INTER_AREA shrink), and hashes with a batched function that is bit-identical
  to the single one. It goes further than checking the two values: it reads
  them from the database and has no setting of its own, so the sides cannot be
  configured apart. A test hashes a synthetic card both ways and requires the
  two to agree to within the blur the synthetic photograph adds.

Stored as a compressed `.npz` rather than JSON: the hashes want to be a
`(rows, 32)` uint8 matrix anyway, because that is the shape the Hamming search
runs on, so the robot loads one straight off disk instead of parsing thousands
of hex strings on a slow ARM core.

**Measured on the real 2083-image database.** Distance from each image to the
nearest image of a *different* card: minimum 46, 1st percentile 60, median 84
bits of 256, with no two cards sharing a hash. Distortions of the *same* image
cost far less: halving the resolution 2 to 4 bits, a brightness shift up to 16, a
blur 0 to 4. Roughly a 3x margin, and the closest pair in the cube is `Fatal
Push` against `Mind Stone` at 46 bits. This is evidence that the **database** can
separate the cube; it is not the phase 0 gate, which is 98% top-1 against real
photographs, where glare, angle and focus have yet to be paid for.

## 4. Physical setup

- **Robot on the draft table itself, at its edge, no box** (2026-12-19, see
  the end of this section). A box was the plan if the on-table view angle
  turned out too shallow, and the 0.7 session and 1.4 were run on one; on the
  table the camera looks down at 46 degrees, which reads a full pack. Aim for
  about **45 degrees or steeper** from horizontal; shallow angles squash the
  art.
- **Drive motors disabled while drafting.** A wheeled robot sitting on a table
  next to a few hundred euro of cardboard is a bad combination with a stray
  joystick input. It comes with entering the drafting sub-mode, see
  [10.3](#103-drafting-is-an-exclusive-sub-mode-of-the-autonomous-mode).
- **A3 landscape mat.** Fifteen sleeved cards in a 5x3 grid with small gaps is
  about 370x285mm. A3 is 420x297mm, and A3 printing is easy.
- **Dark matte surface**, so card edges pop by contrast.
- **Four ArUco markers, one per corner.** OpenCV detects these natively
  (`cv2.aruco`) and returns sub-pixel corner positions plus an ID. They give:
  everything-outside-the-mat rejection (no more detecting a phone, a coaster, or
  a hand as a card); a homography for top-down rectification so cards are proper
  rectangles regardless of view angle; real-world millimetre coordinates, which
  the arm needs for pointing later without a separate calibration; and detection
  of the mat being bumped.
- **Optional:** faint card-sized outlines printed on the mat as a soft placement
  guide. Not enforced: recognition looks for the cards themselves, not at the
  slots.

Resolution check: A3 at 1080p is ~4.6 px/mm, at 720p ~3 px/mm, putting the art
box at 240px or 155px wide. Both are far more than a 16x16 pHash needs.

**The arm camera the robot shipped with was neither**, and was replaced for it
(see the end of this section). It was a 0.3MP 110-degree USB module, so 640x480
was the sensor and not a setting. That is 1.5 px/mm at the theoretical best,
where the 420mm mat fills the frame edge to edge, and about 1.0 px/mm in a
framing that leaves the mat any room in the picture, which puts a card art box
at 50 to 65px wide rather than 155. Two consequences, one softer than it looks
and one harder.

Measured at the camera itself on 2026-09-07, opening the 0.7 session, so this is
no longer the manual's word: the mode probe finds **exactly one mode, 640x480**,
and every larger size asked for (up to 4K) comes back as 640x480 rather than as
an interpolated frame, so there is nothing to raise and no upscaled mode to be
tempted by. The camera also negotiates **YUYV**, not the MJPG the config asks
for, on the V4L2 backend. That costs nothing at this size, since 640x480 at 30fps
fits in USB 2.0 bandwidth uncompressed, and it is worth knowing only because MJPG
is normally what buys a UVC camera its top resolution: here there is no top
resolution to buy. The 1.5 px/mm ceiling stands as written, a card art box about
79px wide with the mat filling the frame edge to edge, before any of it is given
back to framing.

The soft one: it is not obviously fatal. [3.3](#33-the-normalization-contract)
normalizes every card to the same canonical size before hashing anyway, and 0.6
measured that halving an image's resolution costs 2 to 4 bits of a 256-bit hash
against a worst-case separation of 46 bits. What it removes is margin, and
margin is what the phase 0 gate is actually about.

The hard one: framing stops being a detail. At 110 degrees the mat only fills
the frame from about 15 to 20cm away, which is closer than a robot parked at
the table edge will be, and a wide lens at that distance also bows straight
lines, which the four-marker homography does not model. So the options, in
increasing order of effort: **photograph the mat in two or three arm poses** and
associate cards in mat coordinates, which is mostly reuse since the sweep in
[6](#6-glare-handling) already moves the arm and already merges per card;
**move the recognition to the RDK X3's internal camera**, whose own config file
offers 1920x1080, at the cost of the arm's precise positioning and of settling
[10.2](#102-which-board-runs-the-recognition) by hardware rather than by
benchmark; or **fit a better USB camera to the arm**, which is cheap and makes
the original assumption true again. Task 0.7 measures the px/mm on the mat in
every photograph, from the known 378mm between marker centres, so this gets
decided on measurements rather than on this paragraph.

**Decided on those measurements, 2026-09-19: a better USB camera.** The 0.3MP
module failed before a single card was hashed. Aimed as well as its lens
allowed, the far edge of the mat came out at 1.19 px/mm, which makes an 18mm
corner marker about 21px, or 3.5px per ArUco cell, and at that size the far
marker went undetected while a card's art was read as a marker that is not on
the mat (id 17). It was replaced with an **InnoMaker U20-16MP-AF** (1/2.8"
IMX298, 65.8 degrees horizontal, phase detection autofocus, MJPG up to 4K). The
new camera then gave a clean controlled comparison, same camera and same
parking with only the resolution changed: left at 640x480 it reproduced the
failure exactly (0.79 to 1.03 px/mm, marker 0 flickering in and out), and at
2592x1944 it measured **3.20 to 4.18 px/mm**, with all four markers found in
every reading, from the same spot. Aimed properly afterwards, at 48% mat
coverage, the parked view reads **4.00 to 5.34 px/mm**: a card art box 208 to
278px wide and a corner marker about 72px. So the failure was the resolution
and nothing else, and the ~4.6 px/mm the design assumed is not merely restored
but passed. 2592x1944 because it is 4:3 like the sensor, so the whole field of
view is kept, and because photographs taken that large can be downscaled later
to find out how little resolution recognition really needs, where one taken too
small can never be upscaled. The narrower lens also works from a normal
distance and bows straight lines far less. The pose sweep and the RDK X3's
camera remain options, now without a reason to take them.

**Focus stays on auto, deliberately.** The new camera does expose a manual
focus (0 to 800), and locking it was considered and rejected. A focus value
tuned by hand is right for one distance to the mat, and the robot will be parked
a little differently at every draft, by someone with no way to run a focus
sweep. That is the general rule, and focus is only its latest case: **nothing
may need calibrating per setup.** The homography absorbs angle, distance and
height from the markers in every frame, the px/mm is measured rather than
assumed, exposure and white balance are left automatic, and autofocus puts focus
in the same category. (Calibrating per *camera*, once, such as a lens
undistortion in [13](#13-open-questions), is a different thing and stays
allowed.) Precision is not what recognition needs anyway: the hash sees a card
art box of about 200px reduced to 16x16, and 0.6 measured a blur at 0 to 4 bits
against a 46-bit worst-case separation. What would hurt is a frame caught while
the lens is still moving, which belongs to capture (task 1.5): wait until the
sharpness over the mat stops changing before a frame counts. (Since the glare
sweep was dropped, 2026-12-19, nothing moves between looks, and the focus sweep
already waits for two frames to agree, so this wait has nothing left to cover.
The pulled-back second look of [6](#6-glare-handling), if it is ever built,
brings it back.)
If 0.9 still shows
soft frames, most likely the dim ones where phase detection struggles, the next
step is an automatic focus sweep that the robot runs itself on entering drafting
mode, never a number typed into a config.

**Autofocus failed in the 0.7 session, so the sweep is now the plan
(2026-12-13).** It failed before 0.9 was needed to show it. The camera focuses
once when it is opened and then holds, and from the session's parking it
settled outside the sharp range in about half the opens: sharpness over the mat
70 to 145 instead of about 330, with the far corner marker blurred out of
detection. Waiting for the sharpness to stop changing would not have caught
this, because the frames were steady, just steadily out of focus. A sweep over
the manual range from the same parking found every value from 220 to 290 sharp
across the whole mat, near edge and far edge alike. A plateau that wide is easy
for an automatic sweep to find, provided each step waits for the lens to arrive:
a first coarse pass with 0.8 s per step read 200 and 300 as soft, where a finer
pass found them on the edge of the plateau. So **entering the drafting sub-mode
runs the focus sweep and locks the best value for the rest of the sub-mode**
(task 1.4). That still obeys the rule above: nothing is typed into a config, and
the robot measures its own focus every time it is parked. The 0.7 photographs
were taken at the middle of the plateau, 250, which is what the robot will do in
use.

**The sweep as built (1.4, `runtime/focus_sweep.py`).** A coarse pass every 50
over 0 to 800, then a fine one every 10 within 50 of the best, each value read
until two frames in a row agree within 3% (at least 3 frames, at most 3 s), so
the lens has arrived. It keeps the middle of the plateau, the run of values
within 85% of the best that contains it, rather than the single best value,
which on a plateau that flat is mostly noise. Sharpness is measured over the
bounding box of the mat's printed field, where the cards are. On the Jetson it
takes 11 to 14 s for 25 values. **It only counts over the mat:** with nothing
in view it measured the same sharpness from 0 to 800 and kept 475, a number
that means nothing. So when the mat is not found on entering, the sweep runs
over the middle of the frame, where the mat is aimed, in case it was only too
blurred for its markers, and the mat is looked for again; if it is still
missing, the first look that finds it sweeps again over it and reads again,
and what it read at the old focus is dropped. The first run at the robot went
exactly that way: the first frame missed the mat, the sweep over the middle of
the frame found 245, the mat was then found, and the sweep over it kept 250,
the value of the 0.7 photographs.

Combining a near-focus and a far-focus photograph was also considered, and is
not needed: at this framing one focus value covers the whole mat. If a parking
ever leaves part of the mat outside the depth of field, the version that fits
this pipeline is the merge the glare sweep in [6](#6-glare-handling) was
designed with: capture at two or three focus values and keep each card's best
match, rather than blending images whose scale shifts slightly with focus.

**No box, decided 2026-12-19** (Marco, after a test at the robot). The
question started as two worries about 1.5: the arm, reaching forward and down
from the box, had little freedom left to move, and the robot is parked a
little differently every time. Measuring the camera answered both. Its pose
over the mat comes from the four markers (`cv2.solvePnP`), and composing it
with the arm's forward kinematics (the link lengths in the RDK X3 repo's
`urdf/arm.urdf`) places the mat relative to the arm's base. On the box, in
the 0.7 photographs, the camera sat **35 cm above the mat, 11 cm short of its
near edge, looking 55 degrees below horizontal**. The arm's joint angles give
53.5 degrees for its last link, so the camera looks along it. (PLAN 0.7 had
called that view "near top-down"; it is oblique.)

**What is scarce is room in the frame, not resolution.** 0.10 found a quarter
of the resolution reading as many cards as the whole of it, so the camera's
distance from the mat costs nothing recognition needs. The room around the mat
in the frame is what decides how carefully the robot has to be parked, and on
the box there was little: 3.4 degrees at the tightest corner. Parking the robot
2 cm to one side would have lost a marker. Moving the camera closer was not the
way to gain anything either, since at that framing the mat already filled the
frame from top to bottom.

**The box would have been a random object every time** (Marco), so its height,
and with it the arm pose that frames the mat, would change at every draft. The
table is the one fixed reference: standing on it, the arm's base is always
16 cm above the mat, so one stored pose fits every table and only the parking
varies. Three poses were tried on the robot, the robot at the table's edge,
centred on the mat, with a full pack of 15 cards:

| Pose (servos 1 to 4) | Cards read | Look | Camera height, tilt | Room | Parked off and still framed: sideways / closer / further, turned |
|---|---|---|---|---|---|
| Marco's, `[91, 104, 0, 32]` | 15 of 15 | 12.3 s, 8.3 s | 31 cm, 44.5 deg | 7.3 deg | 7 and 6 / 11 / 17 cm, 8 and 7 deg |
| **A, `[91, 70, 64, 0]`** | 15 of 15 | 3.2 s | 34 cm, 46 deg | 8.1 deg | 8 and 6 / 8 / 21 cm, 10 and 7 deg |
| B, `[91, 52, 80, 0]` | 15 of 15 | 3.2 s | 32 cm, 49 deg | 5.7 deg | 7 and 4 / 8 / 11 cm, 8 and 5 deg |

**A is the drafting pose** (`configs/draft_mode.yaml` in the RDK X3 repo, with
the wrist rotation at 91): the most room, the mat centred in the frame where
Marco's pose left the bottom third of it to the table, a slightly steeper
view, and looks three to four times faster (one run each from A and B against
two from Marco's pose, so worth seeing again in use). Why the flatter
view is slower is not confirmed; the likely reason is that its rows sit closer
together in the picture, so more neighbouring sleeves merge into one blob for
the explain-away step of [2](#2-recognition-approach) to separate. The far
edge reads at 1.6 px/mm at the recogniser's half size, against the 1.1 it needs.

**The arm cannot frame the mat much better than that.** In every good pose the
elbow or the wrist is at its stop (A has the wrist at 0), and since the wrist
bends at most 90 degrees below the forearm, the camera's tilt is 90 degrees
minus the forearm's rise: a steeper view needs a lower camera. A search over
every pose that keeps the arm clear of the table and of the robot's body
(behind the base only above the shoulder), on the model above, found nothing
much better; the model predicted A and B within about 1 degree and 1 cm, only
overestimating the room by 1 to 1.5 degrees.

**Parking off is not a problem as long as the mat stays in the frame.** Every
frame finds the mat afresh, and entering the sub-mode measures the focus
afresh, so a robot parked a few centimetres off reads exactly as well. Marco
proposed a script that moves the arm until the camera sees what it saw last
time. Two things argue against it: the arm cannot undo a base offset (of its
five joints only the base turn moves the camera sideways, and it turns the view
with it), and nothing needs the old view back. Pointing in phase 5 included:
it aims by what each frame shows ([7](#7-signalling-the-pick)), not by a
stored view, and the mat's position relative to the arm's base, if anything
needs it, is the joint angles plus the markers in the frame, worked out at
every look, which is how this analysis placed it. What the parking does need
is guidance: PLAN 1.5 puts it on the touch panel when the sub-mode is entered.

**The parking guidance as built (1.5, `runtime/parking.py`).** The measure
is room: the share of the frame between the mat's printed field and each edge
of the frame. The robot counts as parked when every side has at least
`minimum_room` (`configs/parking.toml`, 3%), on 1 s of frames in a row in the
Jetson app, so a robot still being pushed is not taken as parked. Pose A
parked square leaves 11% at the sides and 22% at the top and bottom, and on a
pinhole model of it 3% still counts as parked out to 4 cm sideways, 6 cm
closer, 18 cm further and 4 degrees turned: it tells a robot that cannot be
framed from one parked anywhere it can, without asking for precision nobody
can give by hand. Each instruction is one move in the robot's own terms
("move the robot about 7 cm to its left"), because Marco reads them standing
behind it. Moving back also offers moving the mat away, since the robot
stands at the table's edge. Three choices came out of trying simpler ones on
the model:

- **Moves are predicted, not guessed.** The homography maps the whole table
  plane, not just the mat, so moving the robot is moving the mat the other
  way in table millimetres, and the guide projects the field after each
  candidate move and distance to see the room it would leave. A first version
  scaled distances from the mat's apparent size, and its "closer" and "back"
  came out about 1.5 times too far: in a view this oblique the mat's size is a
  poor gauge of distance along the table.
- **Each move fixes its own sides, the distance first** (since 2026-12-19).
  Closer and back fix the top and bottom of the frame; left and right fix the
  sides. The distance comes first because it scales the mat in the frame.
  Back goes only as far as parks the robot, plus 2 cm for an "about" that
  falls short, and up to 4 cm more when that also fixes the sides in the
  same move. Closer and sideways go on to the middle of the room. The first
  version ranked every move on all four sides, by the summed shortfall and
  then the smallest room, and kept the distance that left the most room.
  That stopped the swinging that ranking by the smallest room alone had,
  each move fixing one side and spoiling another. But a mat further away is
  smaller, so going back made room everywhere and won too often. Back went
  on to the middle of the room, about 6 cm behind where pose A was set up:
  "back 13 cm" where 1 would do, and "back 14 cm" for a robot 5 cm off to
  the side, which 5 cm sideways fixes. Marco saw "back about 26 cm" at the
  robot where 2 or 3 seemed enough. Followed from 405 starts on the model,
  both versions park every time and the robot walks about 14 cm. The new one
  takes 3.2 instructions on average where the old took 3.0, since a robot
  off in two directions now gets two moves. It leaves the robot 1.4 cm
  behind where the pose was set up on average, at most 15 cm, against 8.9
  and 18 cm before, so the cards are read larger and less table is needed
  behind the robot.
- **Two markers are enough** to place the mat: the guide locates it from any
  two, at half size (about 0.08 s a frame on the Jetson). Asking for more
  told a robot that was merely parked off diagonally to uncover a marker that
  was out of the frame, not covered. Only
  with fewer than two in view does it fall back on where those markers sit,
  and it names a marker as covered only when the others place it inside the
  frame.

Tapping LOOK while parking means "go on from here": the parking ends where
the robot stands and the look follows the focus sweep. **A look that cannot
see the whole mat brings the parking back**, then the sweep, since the robot
is about to move: the mat not found, or its printed field running out of the
frame. Not merely short of the parking's room to spare, since such a look
still read every card and a parking would only cost a sweep. Marco found the
need at the robot: LOOK tapped with half the mat in view ended the parking for
good, and every look after it found no mat. A PARK button to re-check on
demand was the other way, and was turned down (Marco, 2026-12-19): it adds a
second button to a narrow strip and a command through the RDK X3, and still
needs the user to notice, where the look is the moment a badly placed robot
matters, and catches a robot bumped between looks too. A new instruction also
shows only once it has held for half a second: with the mat at the edge of the
view a marker is read in one frame and missed in the next, and the text
flipped between "no mat in sight" and a move faster than it could be read. The
outline on the live view stays each frame's own. The guide is in the
library's `runtime/`, not in the Jetson repo with `scripts/aim_camera.py`, so
the PC tests it against that pinhole model and a rendered mat photographed
through it.

**The camera opens at the last focus measured (1.5).** The Jetson app keeps
the focus the last sweep over the mat found (`output/drafting_focus.json`
there) and opens the camera at it. The rule above still holds: the value is
a measurement, never typed in, and the sweep over the mat still runs at every
entering; the kept value only saves the camera's own autofocus, which missed
the mat in about half the opens and then cost a second sweep, over the middle
of the frame (30 s to ready instead of about 17 s). It also lets the live view
start at once: the camera's first full size frame at the kept focus, measured
on the Jetson, already had the exposure of five seconds later and the mat
found, only a warm cast that fades over about 3 s, so the 2 s of reading
after the open is kept only for the camera's own autofocus. Measured
2026-12-19: the mat live on the panel **1.4 s** after entering (it was 15 to
30 s, the first still coming after the sweep), parked at 2.4 s, ready at
17.0 s.

**Keep the camera outside the mat's area.** Seen from straight above, the
camera in pose A sits about 20 cm short of the mat's near edge. While the
camera and the headlight both stay outside the mat's area, the headlight's
mirror reflection cannot land on a flat card, since seen from above it falls
on the line between the two of them. That is the likely reason the headlight never threw a hotspot in the
0.7 photographs, and a reason against a camera brought out over the mat.

**The frame's pixels look taller than they are wide.** The photographs fit a
pinhole camera only with pixels about 4/3 taller than wide (focal lengths 1951
and 2570 px), or with the lens's centre at the very top of the frame, and only
the first agrees with the arm's joint angles. So the 2592x1944 mode is most
likely a 16:9 view stretched to 4:3, which is not what the capture config
assumed when it chose that size to keep the sensor's whole field of view.
Recognition does not care (the homography absorbs it); the open question is in
[13](#13-open-questions).

### 4.1 The printed mat and its geometry artifact

The mat is generated, not drawn by hand, by `offline/generate_mat.py` from
`configs/generate_mat.toml`. Five choices in it are load-bearing:

- **The printable output is a PDF.** Every millimetre the detector reports comes
  from the printed marker size, so the sheet has to come out at exactly 100%
  scale. A raster image carries no physical size that a print dialog respects,
  and "fit to page" is the default nearly everywhere. A PDF states its page size
  in points and is honoured by home printers and print shops alike. A PNG is
  emitted too, but as a preview and as a synthetic detector input, never as the
  thing to print.
- **The PDF writer is hand-rolled** (`offline/pdf_canvas.py`), about a hundred
  lines, rather than a reportlab dependency. The mat is pure vector work, so the
  needed subset of the format is small, and the exact geometry stays under our
  control. `pypdf` is a **development-only** dependency used to read the result
  back in the tests: a format written by hand deserves checking against a real
  parser rather than against itself.
- **Every marker is printed on a white quiet zone.** An ArUco marker's outermost
  ring is black, so on the dark field it would have nothing to contrast against
  and would not be found at all. This is the one place the dark-field choice
  actively has to be worked around, and the layout rejects a zero-width quiet
  zone outright.
- **A 100mm calibration bar** is printed down the left-hand strip, the only part
  of the field no card can legitimately land on. Measuring it takes five seconds
  and is the only thing standing between a silently rescaled print and a constant
  scale error in every coordinate the system produces.
- **The geometry artifact is the contract.** `configs/mat_geometry.toml` is
  generated from the same layout that draws the mat, and is committed. The
  detector reads it instead of recomputing anything, so mat and detector cannot
  drift apart. It is deterministic (no timestamps), so a no-op regeneration is
  not a diff, and a real diff means the physical mat needs reprinting.

The layout **refuses to emit** a mat whose card slots could overlap a marker's
quiet zone, rather than producing a sheet that looks fine and cannot be located
once a card is laid down. That constraint is what sets the marker size: markers
have to be small enough that five 66mm sleeve slots plus their gaps still clear
the corners on a 420mm sheet.

Marker parameters, all config values rather than constants: `DICT_4X4_50`, ids
0 to 3 clockwise from the top left, 18mm square. 4x4 is the right dictionary for
four markers, since the fewest bits means the largest cells and the most robust
detection at a distance; 18mm is ~82px across at 1080p over an A3 width, or
~14px per cell, with headroom left at 720p.

## 5. Sleeves

Cards are in Dragon Shield sleeves. Foils are rare.

The first design found the **sleeve** outline, not the card outline. A sleeve
is ~66x91mm around a ~63x88mm card, so the card content would sit inset by
~1.5mm per edge, and the plan was to crop a fixed inset (~4%) off all edges
before hashing, applied identically to database images and captured images.

**Since 0.8 the window is the card itself**, cut at the pose the hash search
found ([2.5](#25-why-the-hash-finds-the-pose-08)), so the sleeve is no longer in
it at all. The inset stays, for a different reason: it removes the card's own
black border, which differs between old and modern frames, and the outermost
millimetre, where the pose is least sure. It now takes the same share of card
off the database image and the photograph, which the sleeve-sized crop never
did. 0.10 still tunes it.

The sleeve still matters in two places: a white sleeve is marked as card face
by the card finder (so two touching ones merge into one blob, which the
explain-away step in [2](#2-recognition-approach) separates), and an accepted
card is erased from the face mask as a whole sleeve plus a margin.

Dragon Shield backs are opaque and coloured, so a face-down card is trivially
rejected rather than mis-hashed.

Worth confirming which line the sleeves are: Dragon Shield **Matte** (the common
cube choice) makes glare largely a non-issue; **Classic** is glossy and will
lean on where the lamps are, since nothing built yet gets around a lamp's
glare ([6](#6-glare-handling)).

## 6. Glare handling

**What handles glare today:** lamps kept off the side of the mat, the headlight
on (below), and the refuse-to-guess path (PLAN 2.6), which outlines an
unreadable card in red so that a person can move the lamp or the card and look
again. The arm does not move between looks. If the enrollment pass (PLAN 1.7)
or real drafts show that glare costs cards, the arm's answer is **a second look
from a pose pulled back from the mat** (PLAN 1.8, below).

**Only the camera's position moves a reflection, never its angle.** A lamp's
reflection off a flat card sits where the line from the camera to the lamp's
mirror image under the table meets the table. So it moves when the camera moves
to another spot, and then by just part of the camera's travel: the camera's
shift times the lamp's height over the two heights added, about half for a desk
lamp at the camera's height and nearly all of it for a ceiling light. Turning or
tilting the camera only changes which part of the table is in the frame.
Raising or lowering the camera moves the reflection too, along the line from
the camera to the lamp seen from above.

**No side-to-side sweep, dropped 2026-12-19** (Marco). Of the arm's five joints
only the base turn moves the camera sideways, and from the drafting pose
([4](#4-physical-setup)) it can turn only a few degrees either way before a
marker leaves the frame: about 2 cm of camera travel (1 to 3 cm from the box),
which moves a reflection by 1 to 2 cm, against a card 6.3 cm wide.

**The close-up is out of reach too** (found 2026-12-20). It was the other arm
move meant to get around glare: the camera brought in over the unread card, the
mechanism of PLAN 1.8 as first written. From the table's edge the arm cannot
get over the mat at all ([2.2](#22-why-not-ocr-as-the-primary-recogniser)),
and the most it can do toward a card, about 9 cm forward and 7 to 14 cm down,
moves the reflection two opposite ways: forward pushes it away from the robot,
down pulls it back. On a near-row card they leave about 2 cm.

**The pulled-back look** (Marco's idea, 2026-12-20). The arm cannot move the
camera sideways, but it can move it back and down in its own plane, tilting to
keep the mat framed, and back and down both pull a reflection toward the robot,
so they add. On a model of the arm (the planar chain of the RDK X3 repo's
`urdf/arm.urdf`, which places poses A, B and Marco's of [4](#4-physical-setup)
within about 1 cm and 1 degree of what was measured, with the pinhole camera of
`tests/test_parking.py` anchored to pose A as measured, and the arm kept clear
of the table and of the robot's body), from pose A with the mat still framed:

- **Higher and closer is not open:** the camera rises at most 2.5 cm, and
  forward the mat leaves the frame after 2 to 5 cm.
- **Lower** goes 8 cm, with 3% of the frame left around the mat, and moves a
  reflection about 4 cm.
- **Back is the move.** `[91, 134, 0, 0]`, the elbow and the wrist at their
  stops and the shoulder leaning back 44 degrees, puts the camera 8.6 cm back
  and 1.8 cm lower at pose A's own 46 degrees. The mat stays framed, with 8.7%
  room for a robot parked square (A leaves 11%), and its far edge reads at
  1.3 px/mm at the recogniser's half size, against the 1.1 it needs. Further
  back only flattens the view: 10.6 cm at 30 degrees and 1.15 px/mm, and a
  flatter view is slower to read ([4](#4-physical-setup)).

| Move | Camera travel | Reflection, desk lamp 45 cm up | Reflection, ceiling light |
|---|---|---|---|
| Base turn (dropped) | about 2 cm | 1 to 2 cm | about 2 cm |
| Close-up (out of reach) | 9 cm forward, 7 to 14 cm down | about 2 cm | about 2 cm |
| **Pulled back, `[91, 134, 0, 0]`** | 8.6 cm back, 1.8 cm down | about 5 cm | about 7.5 cm |

Two limits:

- **One direction only.** The reflection moves toward the robot, along the
  card's long side (8.8 cm), never across the columns.
- **Maybe not far enough for a desk lamp.** The lamp of photo 006 washed out
  almost a whole card, and 5 cm leaves about half of it clear; whether half a
  card reads is what the test below settles. Keeping each card's best match
  across the two looks (the merge the sweep was designed with, below) needs the
  card readable in one of them. Warping both looks onto the mat and keeping
  each pixel's darker value, since a reflection only adds light, needs only the
  two reflections not to overlap, and is the next step if half a card does not
  read.

What it costs: one more stored pose next to the drafting pose in the RDK X3
repo's `configs/draft_mode.yaml`, and no inverse kinematics or calibration,
since every look finds the mat afresh. It runs only when a look leaves a card
unread: the move, the settling, a look, and back. A robot parked with little
room at the top of the frame loses the mat in that pose, since moving back at
the same tilt raises the mat in the frame; the look can predict that from the
homography it already has, as the parking guide predicts a move of the robot
([4](#4-physical-setup)), and take a smaller step back. Still to find out at the
robot, which is where PLAN 1.8 starts:

- whether the arm, leaning back that far, clears the Jetson head and the
  panel; the model knows only the arm;
- whether the focus locked at pose A holds with the mat about 10% further
  away (its centre about 50 cm from the camera, then 55);
- whether the washed-out card reads: a lamp low at the side as in photo 006,
  looked at from A and from `[91, 134, 0, 0, 91]`.

**The side-to-side sweep as it was designed, before 2026-12-19:**

**Adaptive multi-pose sweep.** Shoot the centre pose first and match everything
possible. Only move the arm left and right for additional angles **if some cards
came back unresolved**. Most packs resolve in one shot, saving several seconds
per pick on the common path. Arm motion plus settle time is slow, so it should
not be paid unconditionally.

**Kept by 0.10, but not needed to pass.** A single shot passes the phase 0 gate
(152 of 155 cards). The three it misses are the two cards a desk lamp washed
out, low across the cards in photos 006 and 007, and photo 007 is the same
scene with the headlight on: the glare comes from the lamp, so another pose of
the camera is what could get around it, and the photographs, all from one pose,
cannot test that. Since the sweep only runs when a card is left unresolved, it
costs nothing when the light is good, so it stays as designed and 1.5 tries it
on the robot. Keeping lamps off the side of the mat is the cheaper fix. (1.5
never tried it: the arm's reach, measured first, ruled it out, as the
side-to-side paragraph above says.)

**Best-of per card, not per frame.** Each card independently keeps its best
match across poses, since the specular hotspot sits on different cards in each
shot. Associating a card across poses is trivial in mat coordinates via the
ArUco homography. The pulled-back look above keeps this merge.

**Answered by 0.10: headlight on.** The rest of this section is the reasoning
before the photographs, kept because it was wrong in an instructive way. Scored
at full size, the headlight never cost a card: under the ceiling light, the
three scenes shot both ways found the same cards at the same distances (a
median within one bit). In the dim room it was the difference between 15 cards
and none, the shot without it having lost two markers (15 against 10 at half
size, where the markers are found); with the lamp low across the cards it found
one card more (13 of 14 against 12) and matched the rest closer (a median of 27
bits against 32). So drafting switches it on.

**The headlight may hurt more than it helps** for the wide shot. A bright point
source aimed at sleeved cards produces specular blowout. If room lighting is
adequate, prefer headlight off for the wide shot and reserve it for close-ups.
To be settled empirically in phase 0.

What the 0.7 session showed by eye, before 0.9 has scored anything: in a dim
room the headlight helped rather than hurt. With only a desk lamp on, which
also threw the robot's own shadow over one card, a shot without the headlight
lost two of the four mat markers and left the shaded card especially dark. With
it, the same scene came out bright and even, with all four markers and no
visible hotspots. The headlight alone in an otherwise dark room gave soft
frames, but no real draft is held in the dark. Glare came from the desk lamp
low across the cards. Off to the side, it washed one card almost entirely out
and dulled another, with or without the headlight. Facing the camera, it blew
out whole cards and blanked a mat marker. So where the room's light sits
relative to the camera matters more than the headlight. A marker can be lost to
glare as well as a card, and the robot can shade the mat itself.

## 7. Signalling the pick

Priority order, since 2026-12-13 (Marco):

1. **Show it on the touch panel.** The panel on the Jetson is always on in the
   autonomous mode and sits beside the camera; the RDK X3's desktop GUI was
   passed over, its headless app showing it only when toggled (2026-12-08).
   It is also where the "look and choose" trigger goes. In the drafting
   sub-mode the panel shows the drafting view in place of its HUD:
   - **The mat seen from above** on the left, warped from the capture with the
     recogniser's own mat homography, rather than the raw camera frame, at the
     screen's full height: 1018x720 of the 5-inch panel's 1280x720, which puts
     each card at about 150x210 px, square-on and laid out as on the table.
   - **Outlines on it:** thin on every card it recognised, thick and in a colour
     of its own on the pick, red on any card it could not read.
   - **A strip on the right**, about 260 px, with the pick's name in large type,
     wrapped, and later the pack and pick numbers.

   **As built (1.6):** the Jetson draws the picture and the panel the strip,
   from the `draft` status, so the strip's words never pass through a JPEG
   and the pick can join it without changing the frames. The warp runs at
   twice the size and is then shrunk by averaging: a warp only samples, and
   the capture's near edge has about twice the pixels per millimetre the
   panel shows. A look's cards are listed by the picture's rows, worked out
   in mat millimetres. The parking keeps the raw camera view, since what
   it shows is where the mat sits in the frame, and so does a look that finds
   no mat, since there is nothing to warp and the raw view shows what went
   wrong.

   **As built (2.5):** a look that sees the whole mat and reads every card
   on it asks the pick engine ([8](#8-pick-engine)) for the pick. The
   Jetson outlines it three times as thick as the others, in cyan, since
   green, red and amber already mean read, unread and parking. The panel
   writes its name under LOOK in the same cyan. The name takes the largest
   of three sizes that holds it whole. In the landscape strip, three lines
   of the large type hold 280 of the cube's 540 names and the middle size
   504; the normal size takes the rest. The pick shows only while the drafting is ready: once another
   look is asked for, it is out of date. Since 3.1 the pack is weighed
   against the robot's pool, and the strip shows the pack and pick numbers
   above the pick ([9](#9-draft-state)).

   **No pick while a card could not be read.** That card might be the one
   to take, so picking among the rest would be the blind guess ruled out
   below. The strip says "No pick: cannot read the card in red" instead,
   which is the panel half of PLAN 2.6, built with 2.5 for that reason.
   There is no pick either when the mat is not whole in the frame. Cards
   past its edge are not read at all, not even as unreadable, and the
   parking comes back instead.

   **Asked once: LOOK again goes on without it (Marco, 2026-12-20).** At
   the robot Marco covered a card and tapped LOOK again and again,
   expecting the second tap to go on; the robot asked every time, and
   only taking the hand away ended it. A card that never reads (a damaged
   one, a foil whose glare stays) would stop the draft the same way. The
   table has been asked, in red and out loud, so a second look at the
   same pack with the card still unread is its answer, and the robot picks
   from the cards it read. Only the look right after the one that asked:
   UNDO, NEW DRAFT, a doubt or another pack in between, and it asks again.
   The note under the first says so, "Fix it, or LOOK again to skip it."
   ("skip" rather than "pick without", to keep it on two lines of the
   landscape strip), and under the pick then "Picked without the card in
   red."; the log line says "pick without the unreadable". The first
   look still does not guess: a card fixed in between is weighed with the
   rest.

   **Names on the cards (Marco, 2026-12-20).** The names list beside the
   picture has no room in the landscape strip. Instead each look's status
   says where its cards lie (`spots`: centre and width as fractions of the
   picture, which is the whole sheet from above, and the kind of outline),
   and the panel can write each name on its card, in the outline's colour,
   "?" on one it could not read, on a dark band, up to three lines a
   little wider than the card: the small type, or a 2.1 mm one where a
   word does not fit, since the portrait picture's cards are about 9 mm
   wide. Off by default, so the outlines stay clear to check, and a tap on
   the picture turns them on and off (Marco's choice over a NAMES button
   in a corner: the picture is the largest target there is). A tap there
   used to open the app; that is now an X at the right of the strip's
   DRAFTING, always there while drafting. Not on the picture's corner: a
   button big enough to hit covers part of a card, more than the marker's
   white patch. The names show only while ready after a look that saw the
   whole mat. Parking or looking, the picture is live or about to change
   and the names would not match it, so a tap on it does nothing.

   **Only the X opens the app, and entering shows the drafting (Marco,
   2026-12-21).** A tap beside a button used to open the app, as on the
   eyes. The app's STOP covers the place of the landscape strip, so
   tapping the players' "+" quickly, one tap beside it and the next one on
   STOP left the drafting. While drafting, a tap outside the buttons now
   does nothing. And the mode is changed from the app's pages, which used
   to stay up to 20 s over the drafting screen, hiding the camera and the
   parking instruction: entering now switches to it at once. Only entering
   does, so the app opened with the X stays as long as it is used. The way
   on to the vision sub-mode is then the X first.

   **A bar moves while the robot works (Marco, 2026-12-21).** Starting takes
   some 12 to 16 s for the focus alone and a look 8 to 16 s, with every
   button grey and the picture still, which looks stuck to whoever does not
   know the robot. Along the foot of the grey LOOK, where one looks for
   whether it can be tapped, a short bar goes from end to end and back. It
   does not fill up: a look can take twice as long as another, so it would
   be a guess, stopping short or jumping. It never moves on an old state
   with the Jetson down or out of reach. Only the bar is drawn again, 0.1 ms
   a frame on the Jetson, which is reading the cards meanwhile.

   **A sound at the end of the draft (Marco, 2026-12-21).** The vision
   mode's "target reached" jingle, once the robot has its last pick: the
   last round's pack down to one card, and that card read. The Jetson sends
   it on the voice's queue, so it follows "I pick ..." rather than playing
   over it, which a command to the RDK X3 to play its own copy could not
   promise. Once per draft: not when the last card is looked at again, but
   again after an UNDO. A table that takes the last card without a look, or
   ends with NEW DRAFT, does not hear it.

   **A ka-chink before a high-value pick (Marco, 2026-12-26).** A cash
   register, made in code, right before "I pick ..." on the same queue. High
   value is a rating of 1750 or more in the pick order
   (`high_value_rating` in `pick_engine.toml`): 23 of the 540 cards, the Power
   Nine among them, about two picks a draft in simulated drafts, so it stays
   special. By the rating whichever engine picks, since the draft model's
   score of a card moves with the pool. Marco passed over the market price,
   which the project does not have (and the cube is proxies). Only for the
   pick, not for such a card seen in the pack: before another card's name it
   would tell the table that a great card is being passed on. It plays every
   time the pick is said, the same pack looked at again included, unlike the
   jingle above, since it is part of that line. The threshold is on the
   ratings' own scale, so other ratings (PLAN 2.3) need another; a test fails
   when it takes in over a tenth of the cube, or leaves out Black Lotus.

   **No list of names in the strip (Marco, 2026-12-21).** It went, in both
   orientations. Under a pick it had room for three names at most in
   portrait and none in landscape, and while the robot looked again it
   showed the pack before's. The strip keeps the look's one line: how many
   cards, the seconds, the players.

   The two halves answer different questions. The name says which card; the
   picture says where it is, and whoever takes it out of the pack for the robot
   finds it by position faster than by reading the titles of 15 cards. The
   picture is also the check on the spot: a box on the wrong card shows at once.

   **The debugging numbers are not on the panel.** Each card's name, distance
   and margin were first meant to go on the overlay, but a card is about
   13x18 mm on the glass, too small for them. They go in the draft log with
   each capture instead (PLAN 3.5, [9](#9-draft-state)), read from the PC
   over SSH.
2. **Say the card name out loud**, from a clip recorded ahead for each card and
   played over the existing audio bridge. Live TTS does not fit the free tier's
   quota ([13](#13-open-questions)), so Marco records the clips a few at a time.
   A pick whose card has no clip yet is shown and not said, so the voice comes
   in bit by bit instead of all at once when the last of 540 is done. Recorded
   in the order of the pick ratings (PLAN 2.3), the first clips cover most of
   the picks, since the robot mostly takes each pack's best-rated card.

   `offline/record_card_clips.py` records them (2026-12-15), one request per
   clip, each named by oracle id, the recogniser's name for a card. Until 2.3
   exists, CubeCobra's draft Elo, already in the cube export, stands in for the
   ratings: it measures how often drafters on every cube take the card over the
   rest of its pack, which is the same question. Every free key Marco has is
   used in turn, so 540 clips take about 9 days on 3 keys. Asking for many
   names in one request and cutting the audio at the pauses would take one or
   two, but was not done: a list is read with list intonation, a pause inside
   "Jace, the Mind Sculptor" can be cut too, and a bad cut is a wrong name said
   aloud, the one thing worse than silence.

   An overloaded model (503 "high demand", or a dropped connection) stops the
   run once 6 of its last 10 requests failed on it, retries included and across
   keys, and the quota not spent waits for a later run. The first version
   stopped after 3 clips failed in a row instead (2026-12-15): that spends 9
   requests of a key's 20 before it stops, and never stops on a steady 70%
   failure rate, since any clip that gets through resets it, which leaves about
   6 clips per key instead of 20. Every failed request is also written to
   `data/voice/api_errors.log`, since the console is gone by the time anyone
   asks why a run stopped.

   **As built (2.4):** the clips are copied to the Jetson by hand, with the
   hash database (the Jetson repo's `docs/jetson_setup.md`), into the
   submodule's `data/voice/cards`. After a look that picks, the Jetson
   looks for the pick's clip by oracle id (`runtime/card_clips.py`) and
   queues it for the speaker once the picture is out. Marco heard it right
   after the picture. It reads only the WAV, not the recorder's manifest:
   the recorder writes a clip only once it passed its checks, and a stale
   one still says the right name. It does check the format. The RDK X3
   writes whatever it is sent straight to ALSA, so a clip at another rate
   would play as noise, with no error anywhere. Such a clip is refused,
   and the log names it. The files are looked up at every pick, so clips
   copied in during a draft are said from the next pick on.

   The clip goes on the queue the voice's answers use, and the Jetson's
   main loop sends that queue to the RDK X3 whether the voice is on or
   off. A second connection was not opened for it: the RDK X3 serves one
   speaker connection at a time, so with the voice on, the two would wait
   on each other, and a pick could not talk over an answer. One limit
   comes with sharing it. The RDK X3 sends speech to the phone or headset
   app instead of the speaker when the last voice request came from the
   app (`last_voice_source`), so after such a request the picks would go
   there too. Not fixed: the drafting does not use the app.
3. **Point with the arm.** Added last, as theatre: if the point is a few cm
   off, the panel and the voice still resolve it. **Since 2026-12-20**
   (Marco) it points from where the robot stands, since from the table's
   edge the arm cannot reach over the mat
   ([2.2](#22-why-not-ocr-as-the-primary-recogniser)). That is enough: the
   camera looks along the arm's last link ([4](#4-physical-setup)), so
   pointing at a card is bringing that card to the centre of the frame, and
   every frame says how far off it is, through the mat's markers, as every
   look does. So it aims by feedback: a first move from where the card sat in
   the look's frame, then the base turn and the tilt corrected until the
   card's centre sits at the frame's centre. The first plan needed a hand-eye
   calibration and enough accuracy from the arm to tell cards ~7cm apart,
   which a hobby arm would fight; feedback absorbs the arm's slop and needs no
   calibration. On the pinhole model of [4](#4-physical-setup) every card
   keeps at least two markers in view when aimed at, the outer cards of the
   near and middle rows exactly two. What is left to find out is **whether a
   person can read it**: neighbouring columns are 7 to 10 degrees apart in the
   base turn, which should read, but rows only 6.5 to 9 degrees apart in the
   tilt, and depth along a pointing gesture is what people read worst. Each
   correction is a command from the Jetson, which sees, to the RDK X3, which
   moves the arm ([10](#10-repository-layout-and-integration)).

**If a card cannot be matched confidently even after a second look, say so**
rather than guessing: outlined in red on the panel, with a line saying it cannot
be read, and out loud too once that one fixed clip is recorded. The red outline
does better than the spoken "the card on the left" first planned, which is vague
on a mat of 15. A robot that asks for help reads as competent; a robot that
confidently drafts a card that is not there does not. It asks once: the same pack
looked at again with the card still unread is the table's answer, and it picks from
the cards it read (since 2026-12-20, above).

The spoken line is one of a few fixed **notices** the clip recorder takes
besides the cards (since 2026-12-20): a `[notices]` table in its config,
name to sentence, recorded before any card, since every draft can need
them, into `data/voice/notices` and a section of the manifest of their
own. One sentence covers one card or several, "I can't read every card.
Check the ones in red.", so it is one request and not one per count. It is
said only when the mat is whole in the frame, as the panel's line is: a
card past the frame's edge is not a card it cannot read, and the parking's
instructions are the answer then.

## 8. Pick engine

Behind a small interface, `pick(pack, pool, pack_num, pick_num) -> card`, so the
implementation is swappable in one place.

- **First implementation: a static pick-order list.** A CSV of
  `card_name -> rating`, pick the highest-rated card in the pack, plus a small
  colour-commitment bonus based on the pool. Roughly 50 lines, deterministic,
  debuggable, and it makes picks that look reasonable to a table of humans.
  Crucially it means the earlier phases are not blocked on any ML.
- **Later: CubeCobra's draftbot.** A trained model with full cube context, open
  source (under ISC when this was written, Apache 2.0 by 4.1). Verify how it can
  be invoked before designing around it; running the model locally is preferable
  to a network call mid-draft.
  Lighter-weight alternatives if it proves awkward to embed:
  `RyanSaxe/MagicDraftBot`, `madrury/mtg-draftbot`.
- **Not useful here:** 17Lands data, which covers retail limited, not cube.

**As built (2.1, 2.2):** `runtime/pick_engine.py`, the interface as `PickEngine` and the
static list as `PickOrder`, with its parameters in `configs/pick_engine.toml`.

- **Cards are oracle ids, not names**, in and out of `pick`. The oracle id is what the
  recogniser reports with each card and what the hash database and the clips are keyed on.
  Names would have broken on the cube's 20 double-faced cards, which the recogniser names
  "Brazen Borrower // Petty Theft" and the cube list "Brazen Borrower".
- **The table is `configs/pick_order.csv`**, one row per cube card: name, colour identity,
  rating, oracle id, best first. It is committed because the robot reads it, and because ratings
  made by hand (2.3) are not regenerable. `offline/build_pick_order.py` writes it from the cube
  list, the same list the hash database is built from, with CubeCobra's draft Elo as the
  rating until 2.3. The name column is only for people; the engine reads the oracle id.
- **The colour bonus.** A card's *fit* is 1 if it is colourless. Otherwise it is the pool's
  count of the card's least-drafted colour over the count of its most-drafted colour, so a gold
  card needs both of its colours. The *commitment* is the number of coloured cards drafted over
  10, capped at 1. A card scores its rating, rescaled so that the table runs from 0 to 1, plus
  0.1 × commitment × fit. Rescaling keeps the bonus a share of the range on any rating scale;
  on Elo it is about 130 points. Colours are the colour identity rather than the cost's
  colours, because the identity holds what a deck needs to play the card: a dual land's colours,
  a back face's, a flashback's. The cube's own colour field was passed over because it lists
  the three Emeritus cards as colourless.
- **Pack and pick number are unused.** How committed the robot is follows from what it has
  drafted, and the pool already says that. A card missing from the table comes after every
  card in it. Both are built from one cube list, so a missing card means a stale table.
- **The bonus stays small, as planned.** In 40 simulated drafts of the real cube, with the
  other seven seats picking by Elo with noise, the robot's 45 picks fit its two main colours
  (colourless included) 46% of the time with no bonus, 59% at 0.1 and 69% at 0.2. 59% is about
  26 cards, about the 23 a deck plays besides its basic lands, and the robot still takes a much
  better card outside its colours. 2.3 can retune it.

**What 4.1 found (2026-12-20): CubeCobra's draftbot is a small network with public weights, and
it runs in numpy.** Easier than any option above, so the lighter-weight alternatives are moot.

- **What the bot is.** No longer the heuristic of the 2020 primer: since 2023 it is a neural
  network, retrained by a pipeline in the repo (`packages/ml`), and the site serves one version
  of it to every bot in every draft. An encoder takes the pool as a multi-hot vector over the
  model's vocabulary (39,290 cards in the version served now) through three dense layers (512 and
  256 with ReLU, then a linear 128); the draft decoder takes those 128 numbers back up (256 and
  512 with ReLU, then a linear layer of one logit per card in the vocabulary). The pick is the
  pack's card with the highest logit; the softmax over the pack's cards that CubeCobra shows is
  only for display. The pool is the whole input: pack and pick number play no part, as in
  `PickOrder`. Its training adds a penalty on land picks, so it does not first-pick lands.
- **Where it is.** Every version is a TF.js graph model published at
  `https://assets.cubecobra.com/model/<version>/` (`encoder/`, `draft_decoder/`,
  `indexToOracleMap.json`, `manifest.json`, `parity.json`), anonymous and unsigned. The version
  the site serves is on any cube page, as `modelVersion` in its embedded props: `20261111-134940`
  on 2026-12-20, trained on CubeCobra's last three years of cubes, decks and picks. The older
  `v3` is also in the public S3 bucket `cubecobra-public`, under `model/`. The repo's licence is
  Apache 2.0 now, not ISC; the weights state no licence of their own.
- **Why numpy, not TensorFlow.** The graph is three fused matrix multiplications per model, bias
  and ReLU, all float32 and unquantized, so the forward pass is six lines of numpy, which
  `runtime/` already has. TF.js, ONNX Runtime or TensorFlow Lite on the Jetson would be a
  dependency for nothing.
- **Why it can be cut down to the cube.** The pack and the pool only ever hold cube cards, so
  every other row of the encoder's first layer meets a zero and every other column of the
  decoder's last layer is never looked at. Keeping the 540 cube cards' rows and columns gives the
  same logits (within 2e-6 on 50 random pools): 883k parameters, 3.5 MB in float32, and 0.1 ms
  a pick on the PC. Stored in float16 it would be half that, and gave the same pick in 5000 of
  5000 random packs and pools. All 540 cards of the cube are in the served model's vocabulary,
  so none needs the stand-in CubeCobra gives a card it was not trained on.
- **Checked against CubeCobra's own reference.** Each bundle's `parity.json` holds Keras's
  outputs for 16 cubes. The numpy forward pass gives the same best card among the 512 sampled
  ones for all 16, with a largest difference of 0.7% of a value (CubeCobra scales by the value
  above 1); float64 gives the same, so the difference is in the reference, which was probably
  computed with the TF32 matrix products TensorFlow uses by default on the A10G GPU it trains on.
- **How it picks, against `PickOrder` (a first look; 4.3 was to be the real comparison, and was
  skipped).** With an empty
  pool its order has a rank correlation of 0.74 with Elo, and its top ten are the same power and
  fast mana. In the simulation above (40 drafts, the seven other seats by Elo with noise), its 45
  picks fit its two main colours 71% of the time against 65% for Elo with the 0.1 bonus in the
  same drafts, with no bonus of its own, and it took the same card as `PickOrder` 48% of the
  time. Its pools read as decks: in the first draft a green-white creature deck with Stoneforge
  Mystic, Ephemerate and Flickerwisp, where `PickOrder`'s ran over four colours.
- **Passed over.** A call to CubeCobra (its ML playground has a draft endpoint, the same model):
  the network mid-draft, for nothing, since local costs 0.1 ms. An LLM picking: the network
  again, and a quota (the free Gemini keys are spent on the clips, [7](#7-signalling-the-pick)).
  `RyanSaxe/MagicDraftBot` and `madrury/mtg-draftbot`: not worth evaluating, since nothing they
  could offer beats a model trained on CubeCobra's own cube drafts that already runs locally.

**As built (4.2):** `runtime/draft_model.py`, `DraftModel`, beside `PickOrder`; which of the two
picks is `engine` in `configs/pick_engine.toml` (`pick_engine.from_config`), the pick order until
4.3. `offline/build_draft_model.py` writes its file.

- **The weights stay out of git** (Marco, 2026-12-20): CubeCobra states no licence for them and
  this repository is public. The builder writes `data/cube/draft_model.npz`, which is copied to
  the robot as the hash database is, and rebuilt with it when the cube rotates; it keeps
  CubeCobra's download, about 160 MB a version, in `data/draft_model/<version>/`, so a rebuild
  for a new cube list downloads nothing until CubeCobra serves a new model.
- **The builder trusts nothing it has not checked.** It reads the graph node by node and refuses
  anything but dense layers with a bias and ReLU or a bias alone, refuses quantized or short
  weights, and refuses a model more than 0.02 off its own `parity.json`; the version served in
  December 2026 is 0.007 off. A network CubeCobra reshapes fails the build, rather than making
  a file that picks nonsense.
- **A card the model does not know is scored from its rating** in the pick order, the rule
  Marco chose over CubeCobra's (ranked last), on the condition that Elo and the model's score
  could be compared meaningfully. They cannot be compared as they stand: Elo is one number per
  card, the logit moves with the pool. A rating can be placed on the model's scale by its
  percentile, though, and where matters. Tested by pretending a known card unknown, each card of
  each pack in turn, over the 1,800 picks of 40 simulated drafts: placed by its percentile among
  the whole cube, the pick stayed the model's own 89% of the time, no better than ranked last
  (88%), because the logit follows the pool's colours and the cube-wide percentile ignores them. Placed among the known cards of its own
  colour identity, it stayed 94%, and when the card was the model's pick it was still picked 64%
  of the time, against 25% and never. So that is the rule, with the cards sharing a colour
  standing in when fewer than 9 share the identity (most colour pairs in a cube).
- **What that rule cannot fix is a new card's Elo.** CubeCobra starts a card at 1200, in the
  bottom 2% of this cube, and moves it by about one point per pick it is in. The cube's 2026
  cards have 600 to 2,400 picks behind them against a median of 70,000, and sit at Elo ranks 420
  to 540 of 540 where the model puts them at 250 to 450. A card the model does not know is
  newer still, so its Elo will place it near the bottom of its colours, close to what ranking it
  last would. The rule earns its keep with a rating someone gives the card by hand in the pick
  order, which 2.3's ratings will be. A card neither the model nor the pick order knows comes
  last.

**The draftbot picks since 4.3 (Marco, 2026-12-21), without the comparison on recorded packs.**
4.3 was to replay the robot's recorded looks through both engines before switching, but the
comparison could only ever have ended in a judgement of picks, not a pass mark: the pick order is
no ground truth to score the model against, and both engines answer the same question from the
same oracle ids, so nothing about the recognition or the draft's handling of a pack could tell them
apart. The recordings were also thin (two drafts of one pack, with almost empty pools, where the
model's reading of the pool shows least), and replaying them only ever compares one pick at a time
with `PickOrder`'s pool, since every later pack already lacks `PickOrder`'s picks. Against that,
the model is CubeCobra's own, trained on its cube drafts, and 4.1's simulations already showed it
staying in its colours with no bonus. Whole drafts at the table will show its picks anyway.

- **Going back is one config value.** `engine = "pick_order"` in `configs/pick_engine.toml`, since
  the Jetson app builds whichever engine it names (`pick_engine.from_config`), and the pick order
  stays committed, as the model's fallback for a card it does not know.
- **No fallback to the pick order when the model's file is missing.** The drafting stops on
  entering with the error saying how to make the file, as it does without the hash database. A
  quiet fallback would leave the robot drafting by Elo while everyone believes it is the model.
- **A stale model shows on the PC.** A test checks that the model built there knows every card of
  the pick order, both built from one cube list, so a model left behind by a cube rotation fails the
  tests before it is copied to the robot.

## 9. Draft state

The robot tracks pool, pack number and pick number. A single misrecognition
silently corrupts the pool for the rest of the draft, so the correction path is
part of the design from the start, not an afterthought:

- Announce the pick out loud and show the boxed frame, so a human catches errors
  immediately.
- A "no, that's wrong" input (button or voice) that re-runs recognition or lets
  a human fix the pool.
- Infer pack boundaries from card count: pack sizes decrease monotonically
  within a pack, so `count > previous_count` means a new pack started. An
  explicit long-press for "new draft" is the override.

**As built (3.1, `runtime/draft_state.py`).** The count rule came with 3.1
rather than 3.2, since the pick number and the moment a pick joins the pool
both follow from it (Marco, 2026-12-20). Each look that sees the whole mat
is placed by its number of cards, read or not: an unreadable card is still
in the pack. Against the last pack seen:

- **The same number** is that pack looked at again, after a card was fixed
  or LOOK tapped twice. Its pick is made again, from the same pool, and
  replaces the one before, so one pack never gives two cards. A look of it
  that could not pick leaves the pack with no pick, as the panel says.
- **Fewer** is the next pick. The last pack's pick joins the pool: the
  table took that card out for the robot before passing the pack on.
- **More** is a new round of packs.

So a pick joins the pool only when the next pack is seen. The pick number
comes from the count, not from counting looks: a round starts at
`pack_size` (15, `configs/draft_state.toml`), or at a larger pack's own
count, and each pick has one card fewer. A pack that went by unseen does
not shift the numbers after it.

**The draft is kept on disk, and entering resumes it** (3.5, Marco,
2026-12-20). Until 3.5 a new draft started at every entering, which
suited testing, but a crash, a power cut or a flat battery lost the
draft. Now each draft is a numbered folder in `data/drafts`
(`runtime/draft_log.py`, `configs/draft_log.toml`) with its state after
every change. Entering goes on with the last one if it still has picks
left and its last change is at most 3 hours old: a crash, or leaving and
coming back the same evening, resumes it, and a test on another day
starts afresh. A draft is over once the last round's pack is placed at
its last card (`rounds`, 3, in `configs/draft_state.toml`). NEW DRAFT
ends a draft for good, so a crash right after it does not bring the old
one back. Until the next look the panel says "Resumed" under the pack and
pick the draft stood at, with the cards drafted, and NEW DRAFT right
below is the way out for a table that wanted a new one. Resuming only
after a crash was the other way offered. But restarting the RDK X3's app
takes the robot out of the sub-mode, which looks like leaving on purpose,
and is harder to tell from it than an unfinished draft is to check. The
RDK X3 resending the sub-mode's state on a reconnection resumes nothing,
since the Jetson acts only on a change of state.

The state is kept whole, the looks UNDO can take back included: 879 kB at
the end of a draft, 17 ms to write on the PC. It goes to a file of its own
first and is then put in place, so a power cut midway leaves the one
before whole. It is read back as it was kept, not rebuilt by replaying
the looks. The fix to one player's count above shows why: a library fixed
since can place a look otherwise than the table saw it placed. A state
kept in another format starts a new draft, and the robot's log says why.
The folders are numbered rather than named by the time alone, since the
Jetson's clock may be behind after a power cut. For the same reason, a
last change later than now counts as recent.

The same folder holds the log that 1.6 sent the debugging numbers to
([7](#7-signalling-the-pick)). Each look gets a line with:

- every card's name, oracle id, distance, margin, runner-up and place;
- the best guess at each card it could not read;
- the focus, the cards the second chance was given, and what the draft
  made of the look.

Each look also keeps its photograph at full resolution: JPEG at 95, about
1 MB, so a draft is about 60 MB. It is written once the panel has the
look, so that it does not delay it, and the robot's own log names it.
UNDO, NEW DRAFT, the players, leaving and resuming get a line too. The
oldest of 20 drafts go as a new one starts. A disk that fails is said in
the log, and the drafting goes on with the draft in memory.

**A new draft can also be asked for, with two taps** (3.2, Marco,
2026-12-20): NEW DRAFT at the foot of the panel's drafting strip, away
from LOOK. The first tap turns it red, saying "Tap again", and a second
within 4 s sends it, as the System page's buttons that lose state do.
Two taps rather than the long-press first planned: the panel already
confirms that way and has nothing that times a press, and a long-press
shows nothing while it is held, so it is easy to cut short or not to
know about. The robot's body buttons, the other place a long-press could
live, stay off. The panel sends it to the RDK X3, which refuses it
outside the drafting sub-mode or with the Jetson unlinked, like LOOK, and
forwards it otherwise. The Jetson queues it behind any look under way,
so it never falls between a look's count and its pick; it empties the
strip, and the picture shows the mat with nothing outlined.

**The count is only as good as the recognition.** A hand over the mat, or
a card the detector misses, makes a pack look one card smaller: read as
the next pick, the pick before joins the pool and the robot picks from
the same pack again; the count coming back then reads as a new pack.
3.3's checks below catch that case; what they cannot put right is 3.4's.

**Checked, not assumed (3.3, Marco, 2026-12-20).** Marco asked whether
the draft should check that everything is as expected rather than assume
it: the count going down by one or starting again at 15, the number of
players asked at the start, each pack coming back after that many picks,
and no duplicates across packs and picks. All of it went in, in this
form:

- **The cards say which pack it is.** The cube is singleton, so two
  looks sharing a card are the same physical pack; the majority of a
  look's cards decides, so one misread does not move it to another pack.
  This is what the count alone could not tell: the pack on the mat one
  card short, the robot's pick gone, is LOOK tapped again after the pick
  was taken out, so no second pick (the robot says it already picked
  there), where the count read it as the next pick. With one player,
  Marco's test of taking one pack down a card at a time, it is the next
  pick: the two cases are the same picture, which is why the number of
  players has to be known from the start rather than inferred. Unless
  the robot made no pick from that pack (it could not read a card): the
  card gone is then not its own, which is a doubt, as it is with more
  players. Unchecked, the draft read it as the table moving on with no
  pick and lost one (Marco at the robot, 2026-12-20: a pick without the
  card it could not read, taken back, then another card taken out).
- **The players are set on the panel**, a - and + under LOOK until the
  first look, starting from 8 (`configs/draft_state.toml`) and kept for
  the drafts after until the Jetson's app restarts. With them, the robot
  knows the pack due: one new to it in a round's first lap, then the one
  it had that many picks before, with as many cards fewer, its own pick
  from it gone, and only cards it had then (or ones it could not read
  then). A pack back after another number of picks is a doubt; confirmed,
  it sets the number. One not back when due, confirmed, leaves the number
  unknown until the first pack back says it. So a wrong number costs one
  confirmation, not a draft.
- **What does not add up is a doubt**: a count other than the one due
  (more cards than the same pack had included), a card already drafted,
  one seen in another pack, one the pack did not have when last seen, a
  pack back early or late. "Last seen" covers the pack on the mat looked
  at again too: at the robot, Marco took a pick out and added a card, and
  the same count went by as the same pack again, re-read and picked from
  anew (2026-12-20). The price: a name misread at one look and read right
  at the next is a card new to the pack as well, so it takes a
  confirmation; misreads past the margin are rare, unread cards are not,
  and a card unread before may turn up read. A doubted look is not placed and the
  robot does not pick; the panel says why in red where the pick goes,
  outlines the cards in question in red, and a notice is said. The table
  checks and puts it right, and looks again. **The same doubt on the next
  look confirms it** (Marco's choice): the table found nothing wrong, so
  the look is placed and the robot picks. The table is never stuck, which
  a refusal without a way past it would have done, say with a card truly
  lost on the floor.
- **Doubts are shown, never acted on.** DESIGN 2.3 planned the singleton
  rule as a hard filter on the match. A conflict proves a misread
  somewhere but not on which side: an earlier look may be the wrong one,
  and a filter would then force a second misread silently. So no card is
  dropped from a pack or a candidate set for a doubt. One exception points
  the other way: **a second chance for a card not read.** When the next
  pack is one seen before (the pack on the mat again, or the one due
  back), the recogniser searches a card it could not read again among
  that pack's cards alone, less those already read. The margin is then
  to the nearest of those, not to the whole cube, which reads a card
  with a near-twin in the cube; the distance limit still holds, so a card
  that is none of them stays unread. A card already read is never read
  again this way: a read that contradicts the draft is a doubt.

In an 8-player draft, 7 of every 15 looks are packs back, checked card by
card; the first lap is checked by its count and against every card seen
before. Within one look, the recogniser already keeps one card per name.
The weakness left: a confirmed doubt goes into the draft as the table
confirmed it, including a card the robot already has. UNDO (3.4, below)
takes such a look back while its pack is still on the mat; past that, the
pool is not corrected.

**The correction is UNDO, taking back the last look (3.4, Marco,
2026-12-20).** Of the two ways first planned, re-running recognition was
already there: LOOK again re-reads the same pack and makes its pick again.
Fixing the pool by hand would mean naming cards out of 540 on the panel,
for errors that are rare: a pick misread past the margin (none in the
gate), or a card in the pool the robot never got. What 3.3 left open is a
look the draft went on with wrongly: a doubt confirmed by mistake (looked
at again with the hand still over a card), or a wrong pack that added up.
That is noticed as the pick is said, with the pack still on the mat. So
UNDO, two taps like NEW DRAFT, takes the draft back to as it was before
the last look placed: its pick goes, the pick before is out of the pool
again, and the pack and pick numbers go back, with the players too if
that look set them. The next look is judged afresh, never as the
confirmation of a doubt. Tapped again, UNDO takes back the look before,
as far as the start of the draft, though in practice only the last
look's pack is still on the mat to look at again. The strip then says
"Pack 1 · pick 3", "Taken back" and "Put the pack right, then LOOK.",
naming the look by its pack and pick, since the table never sees look
numbers. The library keeps a copy of the draft state from before each
look placed: a whole draft is 45 copies of a few small sets, 23 ms in all.
Renaming a misread pick and a pool editor were offered and not chosen.

On the panel, UNDO is shown once a look is placed. Before that it would
only be grey, and the players' - and + need the room. In the portrait
strip it sits beside NEW DRAFT. The landscape strip is too narrow for
both labels side by side, so there UNDO sits above NEW DRAFT, both 6 mm
tall, with NEW DRAFT the lower, furthest from LOOK. The pick and its note
fit the room left above them: a long name goes to smaller type rather than
being cut, and a long doubt takes the note's line, since the notice said
aloud says what to do too.

## 10. Repository layout and integration

Three pieces, mirroring the existing `robot_link` pattern:

| Where | What |
|---|---|
| **This repo** (`mtg_cube_draft`) | Database builder, card detection and matching, draft state machine, pick engine. Pure Python plus OpenCV, no robot imports, own tests and sample images. |
| **Jetson repo** (`voice_robot_interaction`) | Thin adapter: own the arm camera while drafting, call the library, show the overlay and the trigger on the touch panel, send the result over the link. |
| **Robot repo** (`yahboom_rdk_x3_robot`) | The drafting sub-mode of the autonomous mode ([10.3](#103-drafting-is-an-exclusive-sub-mode-of-the-autonomous-mode)), motors off while in it, TTS playback, later arm pointing. |

Consumed as a **git submodule**, same as `robot_link`, for consistency with the
existing pattern. The messages between the two computers belong in `robot_link`,
since both need them: the command channel's in `robot_link/drafting.py`, the
touch panel's in `panel.py`, both since 1.3. Fewer than first planned: the
recognition result never leaves the Jetson
([10.4](#104-who-tells-whom-what)).

### 10.1 Internal split: `offline/` vs `runtime/`

- **`offline/`** runs only on the development PC: Scryfall download, hash
  database construction, mat generation, test harness, accuracy reports. Free to
  use modern Python and whatever dependencies it likes.
- **`runtime/`** runs on the robot: detect, warp, hash, match, draft state,
  pick. Stays lean, minimal dependencies. Only this half runs on the robot,
  though the whole repo is the submodule (git cannot take a folder of one): the
  Jetson repo carries it at `mtg_cube_draft/` since 1.2.

The PC-only half is named `offline/` rather than `build/` because `build/`
collides with the conventional Python build output directory, which is
gitignored.

The shared `paths.py` and `config.py` sit at the package root and follow the
stricter `runtime/` rules, since both halves import them.

### 10.2 Which board runs the recognition

**The Jetson, confirmed by 1.1.** The same code on the same 20 photographs took
146 s on the Jetson and 559 s on the RDK X3, and the Jetson gives the same cards
as the PC. This was left open at first, when the inputs pointed different ways.
By December 2026 every one of them points at the Jetson:

| Factor | Favours |
|---|---|
| Camera is physically attached there, so full-resolution frames need no transport | Jetson |
| Faster CPU | Jetson |
| Python version: the Jetson runs 3.12 since its reinstall, the RDK X3 is on 3.8 ([11](#11-tooling-and-python-versions)) | Jetson |
| The touch panel, where the overlay and the trigger go ([7](#7-signalling-the-pick)), is attached there | Jetson |
| Coral USB Accelerator is plugged in there, unused since the BPU took over YOLO | Neither: it is USB, and could move ([2.4](#24-plan-b-if-phash-fails-the-phase-0-gate)) |

The original case for the RDK X3 rested on the arm camera's frames being
"already relayed" there on port 65433. That no longer holds: the relay only runs
while the RDK X3's ROS2/VR connection is switched on, which is off at every
start, and it carries the Jetson app's 640x480 JPEGs, a quarter of the width
recognition is planned around. Running on the RDK X3 would mean building a new
full-resolution transport, for no gain.

`runtime/` stays board-agnostic anyway. The guess that none of this was
load-bearing, the work being "a few milliseconds of DCT per card", was wrong:
finding each card's pose costs dozens of hashes per card, and the CPU is what
sets the time of a pick ([2.5](#25-why-the-hash-finds-the-pose-08)).

### 10.3 Drafting is an exclusive sub-mode of the autonomous mode

**Decided 2026-12-08.** Drafting is entered as a sub-mode of the robot's
autonomous mode, and while in it the drafting pipeline **has the robot to
itself**. Entering the sub-mode
reserves the arm camera, switches the drive motors off, and starts everything a
pick needs (camera open at full resolution, hash database loaded, draft state
restored), and all of it stays up until the sub-mode is left.

Nothing else is expected to keep working alongside it. Nobody drives the robot
or runs the vision tracking during a draft, so supporting that would be
complexity spent on a case that does not happen. Concretely:

- **The camera is not shared.** The Jetson app opens the arm camera on demand
  (640x480 at 5 fps, closed after 30 s idle, about 2 s to reopen), for voice
  requests and the VR stream. Drafting does not go through that or negotiate
  with it: it takes the device at 2592x1944 for the whole sub-mode and gives it
  back on leaving. No per-request resolution switch, no sharing protocol.
- **Start-up is paid once.** The reopen, the focus sweep and the database
  load happen on entering, not per pick, so a pick costs capture plus
  recognition, which is what keeps the draft pacing risk in PLAN manageable.
- **Motors off** is part of entering the sub-mode, which is how the requirement
  in [4](#4-physical-setup) is met.
- **The arm takes the drafting pose** on entering, and folds on leaving, as it
  does everywhere outside the arm sub-modes (the RDK X3 folds it whenever one
  is left). The pose is the robot's, five servo angles in the RDK X3 repo's
  `configs/draft_mode.yaml`, recorded once by aiming the arm with the
  controller; the robot is parked at the mat to fit it, so it is not
  calibration per setup in the sense of [4](#4-physical-setup). Since
  2026-12-19 it is the pose for the robot standing on the table at its edge,
  with no box, and the touch panel guides the parking (PLAN 1.5). It moves
  before the Jetson is told, so the arm has arrived by the time the camera
  has opened and settled. No other pose follows it: the glare sweep was
  dropped ([6](#6-glare-handling)), so the arm stays put until the sub-mode
  is left. The pulled-back second look of [6](#6-glare-handling) would be the
  first other pose, if glare proves to cost cards.

**Its sibling is the vision tracking** (Marco, 2026-12-13). On the RDK X3 the
autonomous mode becomes two sub-modes, vision and drafting, the way the
user-controlled mode already has wheels, forward and inverse kinematics, and
the panel's "next sub-mode" button moves between them. The old
`autonomous_vision` mode had no sub-modes, so 1.4 renamed it `autonomous` and
gave it its two. Being
siblings makes them exclusive by construction, which is what the drafting
needs: the tracking drives the wheels, and the drafting wants them off. The
camera is not what keeps them apart, since the tracking uses the RDK X3's own
camera, on its BPU, and the drafting the arm camera on the Jetson.

**Drafting comes first** (Marco, 2026-12-20): from the user-controlled mode,
"next mode" enters the drafting, and "next sub-mode" moves on to vision. The
order is set where the RDK X3 registers the sub-modes (`add_sub_mode`, whose
`first=True` the drafting gets in `draft_mode.py`), and it holds whichever of
the two registers first.

Until then vision came first (Marco, 2026-12-13), as before the split, so that
entering the autonomous mode still started the tracking. I had proposed
drafting first back then, because with vision first the way to the drafting
passes through vision, and for the moments it is in vision the tracking can
drive the wheels toward a target it sees, with the cards and the mat in front
of the robot. That was accepted as a known risk while the robot sat on its
base with the wheels free. In a real draft it does not: since 2026-12-19 it
stands on the table at its edge, with no box ([4](#4-physical-setup)), so that
moment in vision had its wheels on the table next to the drop. Drafting first
removes the risk.

**The cost moved to the way to vision**, which now passes through the
drafting: for a moment the arm swings to the drafting pose, the headlight
comes on and the Jetson starts taking the arm camera, until "next sub-mode"
folds the arm and gives it all back. The Jetson copes with a leave while it is
still starting (the stop queued behind the start closes whatever was opened),
and a drafting left before its first look leaves no draft folder on disk
(PLAN 3.5). The voice's `next_mode` lands there too: asked for the next mode,
the robot now takes the drafting pose rather than starting the tracking.

### 10.4 Who tells whom what

**Settled by 1.3**, as `robot_link/drafting.py` and `robot_link/panel.py`
spell out:

- **The RDK X3 owns the sub-mode.** Entering and leaving it, it sends the
  Jetson `set_draft_mode` with `active` true or false. That is a state, not an
  event: it is sent again whenever the Jetson connects, so a Jetson app that
  restarts mid-draft picks the draft up again instead of waiting for a mode
  change that already happened.
- **The trigger goes through the RDK X3.** The panel's "look and choose" is a
  panel command (`draft_look`), like every other button, which the RDK X3
  forwards to the Jetson over the command channel, or refuses with the reason
  (not in the sub-mode, the Jetson not connected), which the panel shows. The
  panel runs on the Jetson, so a direct line to the Jetson app would save a
  hop over the wired link, a few milliseconds. But that app's status server
  takes no commands, and opening a second command path into it for one button
  would double what the panel has to speak, while the RDK X3, which knows the
  mode, is the one placed to refuse. A button on the robot's body can trigger a
  look the same way later.
- **The result stays on the Jetson.** Everything that uses it runs there: the
  panel reads it from the Jetson app's status (`draft`, with the names of the
  last look) and frames (the drafting view of [7](#7-signalling-the-pick)), and
  the speech clips are played from there, only streamed to the RDK X3's
  speaker as audio. So
  the `pack_recognized` and `pick_made` messages first planned in
  [10](#10-repository-layout-and-integration) were not made: nothing on the RDK
  X3 would read them.
- **The Jetson asks the RDK X3 for nothing yet.** The pointing
  ([7](#7-signalling-the-pick)) is the first thing that will, or the
  pulled-back second look of PLAN 1.8 if it is ever needed, and their messages
  come with them. The side-to-side glare sweep would have been first, and was
  dropped ([6](#6-glare-handling)).

## 11. Tooling and Python versions

**uv on the PC.** New standalone repo, no legacy, clean wheels for every
dependency (numpy, opencv, imagehash, requests).

This section was written when both boards were assumed to be stuck on old
system Python: the RDK X3 is Ubuntu 20.04 / Python 3.8 with a vendor OpenCV,
and the Jetson Nano on JetPack 4.6 is Ubuntu 18.04 / Python 3.6. **The Jetson
half of that is out of date.** Since its reinstall in December 2026 the Jetson
repo runs from a uv venv on **CPython 3.12** with **`opencv-python` 5.1** from
pip (`docs/jetson_setup.md` in `voice_robot_interaction`); the system 3.6 and its
broken vendor OpenCV are no longer used for anything. The RDK X3 is unchanged.

The rules below stood until task 1.1 confirmed which board runs `runtime/`
([10.2](#102-which-board-runs-the-recognition)), because keeping them cost
little and dropping them early would have been hard to undo. 1.1 confirmed the
Jetson, and revisited two of them:

- **The OpenCV pin follows the Jetson: `opencv-python>=5.1,<6`** on the PC,
  since 2026-12-13. OpenCV 4.13 and 5.1 recognised differently from the same
  photo ([2.5](#25-why-the-hash-finds-the-pose-08)), so the tests have to run on
  the major version the robot runs. Plain `opencv-python`, as on the Jetson: ArUco
  is in the main package since 4.7, and nothing here uses a contrib module.
- **The py38 floor went: everything is Python 3.12**, decided by Marco on
  2026-12-13. The RDK X3, the only board on 3.8, is no fallback: 3.8 times
  slower than the Jetson, 27 to 50 s for a full pack. And with the PC on OpenCV
  5 and the RDK X3 on 4.7, the 3.8 syntax alone no longer guaranteed the code
  ran there anyway. Gone with it: the py38 ruff target as the repo-wide default
  and the two `ruff.toml` overrides lifting `offline/` and `tests/` back to
  py312; `vermin` and `vermin.ini`, which were the real check, since ruff's
  target guides its lint rules without rejecting newer syntax; the
  `typing.Dict` / `typing.Optional` annotations and `# type:` comments that
  vermin's strict mode forced; and the `tomli` fallback for interpreters
  without `tomllib`.

What stands:

- Keep `requires-python = ">=3.12"` in `pyproject.toml`. It describes the dev
  environment, which is now also the robot's version. The robot never installs
  this project: the Jetson repo's venv provides OpenCV and numpy.
- **Treat OpenCV as assumed-present at runtime**: declared as a dependency for
  PC development, simply imported on the robot against the build the Jetson
  repo's venv has. Same pattern the existing robot code uses for the hobot
  libraries. It was pinned `<5` on the PC at first, on the assumption that the
  boards would stay on OpenCV 4.x for their whole life; the Jetson moved to 5.1,
  and the pin followed it (above).
- Commit `uv.lock`, but understand it is for PC reproducibility only. The robot
  never reads it; what has to match is the major versions, which is why the
  OpenCV pin follows the Jetson.

## 12. Conventions inherited from the robot project

- **Every CLI parameter must also live in a config file** (TOML under
  `configs/`), with a usable default. Running any script with **zero CLI
  arguments** must work, because scripts are launched from the IDE Run button.
  CLI args are overrides layered on config values, never the only way in. A
  config-only script with no CLI at all is fine and often preferable.
- **One exception to one config per script: the recogniser's parameters**
  live in the shared `configs/card_recogniser.toml` (since 0.9), read by
  `recognise_photos.py`, the scoring harness `score_photos.py`, and the
  robot's drafting service later. The harness exists to tune exactly those
  values, and a copy in each script's config would let what the PC scores
  drift away from what the robot runs. Each script names the file in its own
  config (`recogniser_config`), so the zero-argument rule still holds.
- **Paths must not depend on the current working directory.** The same script
  may run with the CWD at the project root or at the script's own folder.
  Anchor to a stable reference via a single shared project-root helper, not
  scattered `__file__` arithmetic.

## 13. Open questions

- ~~Is the cube list actually on CubeCobra, and does it export with per-card
  printing IDs?~~ **Answered by 0.4.** It is the MTGO Vintage Cube,
  <https://cubecobra.com/cube/list/modovintage>, and the JSON export goes further
  than printing IDs: each entry carries Scryfall's `oracle_id` and `scryfall_id`
  outright, so no card is ever resolved by name. The CSV export has no ids but
  does carry `Set` plus `Collector Number`. Two consequences. First, the default
  in [3](#3-card-variants-and-proxies) still stands: an oracle id is exactly what
  a `unique=art` search takes, so having the printing costs nothing and every art
  is still fetched. Second, **the list rotates** (123 of 540 cards changed
  between December 2024 and August 2026), so the export is refreshed and the hash
  database rebuilt before a draft, and the enrollment pass in
  [3.1](#31-enrollment-pass) is what catches the case where nobody remembered to.
- **Does the arm camera's lens need calibrating out?** Much less likely since the
  110-degree module was replaced by a 65.8-degree one ([4](#4-physical-setup)),
  but not ruled out. A wide lens bows straight lines, and the mat-to-image
  homography in
  [2](#2-recognition-approach) assumes a pinhole projection, so a card near the
  frame edge stays curved after rectification and hashes worse than one in the
  middle. If 0.7's photographs show it, the fix is a standard
  `cv2.calibrateCamera` pass and an undistort before anything else, which is an
  afternoon and one extra artifact, not a redesign. The printed mat is itself a
  usable calibration target, since every marker corner has known millimetre
  coordinates.

  **Evidence from 0.8:** the four-marker homography reprojects three markers
  within 0.4 mm and marker 0, at the far top-left corner of the frame, about
  1.4 mm off, in every photo. That is the pattern of lens distortion at the
  frame's corner. The card finder absorbs it with a 3 mm inset on the field and
  the pose search with its reach, so nothing has failed on it yet; 0.10 decides
  whether the calibration pass is worth it.

  **Answered by 0.10: no.** Distortion would show as cards matching worse the
  further they lie from the frame's centre, and they do not: over the 152 cards
  of the gate photos the correlation is 0.08, and the cards nearest marker 0, at
  the mat's top-left, match at a median of 23 bits against 24 elsewhere. The mat
  fills only the middle of the frame (no card lies more than 60% of the way to
  a corner), which is where a lens bows least.
- **Which camera, given [4](#4-physical-setup)?** **Answered 2026-09-19:** a
  better USB camera on the arm, an InnoMaker U20-16MP-AF at 2592x1944, measured
  at 4.00 to 5.34 px/mm on the mat once parked. The robot's 0.3MP camera could
  not hold the mat's corner markers, and the RDK X3's internal one, fixed to the
  chassis and on the other board, was never needed. What stays open is how much
  of that resolution recognition actually uses, which 0.10 answers by
  downscaling the 0.7 photographs.

  **Answered by 0.10: half.** Shrunk to three quarters, half, three eighths
  and a quarter, the gate photos gave 151, 152, 152 and 152 of 155, against 152
  at full size, and none wrong at any scale. The hash only looks at 64 x 64
  pixels, so the card window's 58 mm short side needs about 1.1 px/mm; half
  gives 1.9 to 2.7, a quarter falls short of it on the mat's far edge. Shrinking
  also helped where nothing was expected: from half down, the markers were found
  in the dim photo_002, where the full size lost two, so the photos kept apart
  from the gate went from 16 to 26 of 33. It does not save time, since the
  search runs in mat millimetres whatever the photo's size. **The camera still
  captures at 2592x1944** and recognition shrinks it: a native lower mode bins
  and compresses differently and was never tested.
- Dragon Shield **Matte** or **Classic**? Decides how much glare matters, and
  so whether the pulled-back second look of [6](#6-glare-handling) is ever
  built.
- **Is the 2592x1944 mode a 16:9 view stretched to 4:3?** Found 2026-12-19
  ([4](#4-physical-setup)): the photographs fit a pinhole camera with pixels
  about 4/3 taller than wide, and the camera's tilt that fit gives agrees with
  the arm's joint angles. If so, a mode that keeps the sensor's 4:3 field (its
  full 4656x3496, say) would show about a third more vertically, which is free
  room in the frame, and anything that turns pixels into angles, such as
  phase 5's first aiming move, has to model the stretch. The
  check is a photograph of the mat at each mode, with no arm motion, comparing
  the fitted focal lengths.
- ~~What Python version does the Jetson repo target?~~ **Answered December
  2026:** CPython 3.12 in a uv venv, since the Jetson's reinstall
  ([11](#11-tooling-and-python-versions)). It no longer argues for the RDK X3
  in [10.2](#102-which-board-runs-the-recognition).
- ~~Headlight on or off for the wide shot?~~ **On**, answered by 0.10 in
  [6](#6-glare-handling).
- **Is a dark field actually the right background?** [4](#4-physical-setup) picks
  it so card edges pop by contrast, but the contour stage sees a modern card's
  own black border against it, which is the low-contrast case rather than the
  high-contrast one. A mid-tone saturated colour would separate cleanly from both
  black-bordered and white-bordered frames, and would allow segmenting by hue
  rather than by intensity alone. Heavy near-black ink coverage also tends to
  print glossy, which works against the "matte" part. It is one config value in
  `configs/generate_mat.toml` and one reprint, so this is cheap to settle
  empirically in 0.9 rather than to argue about now.

  **Evidence from 0.8:** the prediction held. The printed field photographs at
  grey 94 to 113 and a black sleeve at 113 to 125, so no outline could be found
  at all ([2.5](#25-why-the-hash-finds-the-pose-08)). The design no longer needs
  one, since the hash finds the pose from a rough seed, but a field that sets
  off black borders would still make the seeds better and the merged and
  partial blobs rarer, which is where the 0.7 misses and the slow photos are.
  It stays a 0.10 question, now with that as the criterion.

  **Evidence from 0.10, and a recommendation rather than an answer:** every
  photograph is on the dark field, so they cannot compare it with another. What
  they show is where it costs. Of the gate's misses, none is a black border lost
  against the field; the remaining three are glare. Dark Ritual, a dark card
  in a black sleeve, came out as fragments of a face and was missed until the
  smallest blob searched went down from 1200 to 800 mm²; that is exactly the
  case a mid-tone field would make robust. **Keep the dark field for now** and
  let the enrollment pass ([3.1](#31-enrollment-pass)), which sees every black
  card of the cube, decide: if dark cards are missed there, reprint with a
  mid-tone field.
- **What OpenCV version do the boards actually have, and does it include
  `cv2.aruco`?** Ubuntu 20.04's `python3-opencv` is 4.2, which predates the
  `cv2.aruco.ArucoDetector` class introduced in 4.7. If the board is on 4.2, the
  mat detection needs either the legacy `Dictionary_get` /
  `DetectorParameters_create` API, a small compat shim, or a newer OpenCV
  installed from a wheel. Development is on 4.13. Settle this before writing the
  ArUco code in task 0.8.

  **Answered for the Jetson, December 2026:** `opencv-python` 5.1 from pip.
  ArUco has been part of the main package since 4.7, so the contrib build is not
  needed and the modern `ArucoDetector` API is available on both the Jetson and
  the PC. 0.8 uses that API. It still has to be confirmed on the robot itself,
  which the aim tool does before the 0.7 session. The RDK X3's version only
  matters if 1.1 overturns [10.2](#102-which-board-runs-the-recognition).

  **Answered for the RDK X3 by 1.1:** system Python 3.8.10 with OpenCV 4.7.0
  (with `ArucoDetector`), numpy 1.24.3 and tomli 2.0.1. The recogniser runs
  there unchanged, 3.8 times slower than on the Jetson, and 1.1 did not
  overturn 10.2.
- **Which voice says the pick?** Found during 1.3, to settle in 2.4. The robot's
  speech is Gemini TTS (`gemini-3.1-flash-tts-preview`), on the free tier, which
  allows about 20 requests a day per model and is shared with Marco's own voice
  use. A draft is 45 picks, so one request per announcement does not fit in a
  day, let alone with the asking-for-help lines of
  [7](#7-signalling-the-pick). Candidates: one clip per card recorded ahead,
  the way the robot's fixed notices already are (540 cards at 20 a day is a
  month, unless one request can say many names and the clip is cut), a speech
  engine that runs on the Jetson itself, or a paid tier.

  **Answered by Marco, 2026-12-13:** clips recorded ahead, a few at a time,
  and the touch panel is the signal in the meantime and after: a pick is said
  when its card's clip exists ([7](#7-signalling-the-pick)).

## 14. References

- [tmikonen, magic-card-detector](https://tmikonen.github.io/quantitatively/2020-01-01-magic-card-detector/), contour plus pHash, the canonical writeup
- [hj3yoo/mtg_card_detector](https://github.com/hj3yoo/mtg_card_detector)
- [Moss Machine](https://kairicollections.github.io/Moss-Machines-Magic-the-Gathering-sorting/), 256-bit pHash, contour plus perspective correction
- [CubeCobra](https://github.com/dekkerglen/CubeCobra) and its
  [DraftBot primer](https://cubecobra.com/content/article/5f946f71e8f97310047fe794), which
  describes the 2020 heuristic bot, replaced since by a network. The network's code, as read
  for 4.1 at commit 5730c54: `packages/ml/ccml/model.py` (the layers),
  `packages/recommenderService/src/mlutils/ml.ts` (`draft`, the pick),
  `packages/utils/src/drafting/mlScoring.ts` (the pack's ranking and the rule for cards it does
  not know) and `packages/utils/src/ml/modelBundle.ts` (the published bundle's layout)
- [RyanSaxe/MagicDraftBot](https://github.com/RyanSaxe/MagicDraftBot),
  [madrury/mtg-draftbot](https://github.com/madrury/mtg-draftbot)

Note on the CV references: all are 2018-2020 era, so expect old OpenCV APIs and
bit-rot. Plan is to try one as a phase 0 spike, then own the code rather than
depend on an unmaintained package.
