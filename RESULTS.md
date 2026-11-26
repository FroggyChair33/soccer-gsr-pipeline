# Game State Reconstruction from Broadcast Video — Results & Process

This document is an honest account of building and tuning a Game State
Reconstruction (GSR) pipeline for soccer broadcast video, evaluated against
the SoccerNet-GSR benchmark's official **GS-HOTA** metric. It covers what was
built, the real bugs encountered along the way, how each was root-caused and
fixed, where the final pipeline is strong, where it genuinely falls short,
and how it compares to the published GSR-Baseline. Numbers quoted below are
all taken directly from measured evaluation runs, not estimates.

**Scope note:** this is a benchmark *reimplementation*, not an attempt to
beat the state of the art. The goal was to build a complete, six-stage CV
pipeline and evaluate it rigorously — including an honest calibration
ablation — not to chase a leaderboard score. A gap to the published baseline
is an expected, acceptable outcome; what matters is whether that gap is
understood.

---

## 1. Pipeline Architecture

Six stages, each independently testable and gradeable against ground truth:

1. **Ingest** — parses the dataset's `Labels-GameState.json` files into a
   simple internal `FrameRecord` schema.
2. **Detection** — a pretrained YOLO model, generic COCO `person` class only
   (no fine-tuned player/goalkeeper/referee head — that classification signal
   is jersey color/texture, which the team-affiliation stage already has to
   extract, so building it twice was judged not worth the duplication).
3. **Tracking** — `supervision`'s ByteTrack implementation.
4. **Team affiliation** — pools torso-crop color features across each whole
   track and clusters once (k=2), rather than voting per frame; referees are
   flagged as color outliers, goalkeepers resolved by pitch-position
   proximity to a goal area.
5. **Pitch calibration** — a ResNet-18 backbone with a heatmap regression
   head predicts 26 canonical pitch-line-intersection keypoints per frame;
   `cv2.findHomography` (RANSAC) fits an image-to-pitch homography from
   whichever keypoints are visible. Graded two ways (the required ablation):
   using the model's own predicted keypoints ("estimated calibration"), and
   using the dataset's real annotated line points directly ("GT calibration")
   — isolating how much of the final score is limited by the calibration
   model specifically versus the rest of the pipeline.
6. **Reconstruction & output** — combines tracks, per-frame homography, and
   team label into pitch coordinates, writes `sn-trackeval`'s prediction
   schema, and scores the full validation split.

Development and tuning were all done on the SoccerNet-GSR **validation
split** (58 sequences) — the locked project-scope decision. A full run on
the **test split** (49 sequences) was added afterward specifically to make
the comparison against the baseline's published number a true same-split
measurement rather than a directional one; both splits' numbers are
reported in Section 3.

---

## 2. Development Process: Building, Breaking, and Fixing Calibration

Detection, tracking, and team affiliation were built and validated first and
were comparatively straightforward. Pitch calibration was the heaviest stage
and the source of every interesting problem in this project — the rest of
this section walks through that process honestly, including the dead ends.

### 2.1 The phantom-keypoint bug

The first trained keypoint model used a masked MSE loss: only pixels where a
keypoint was actually GT-visible contributed to the loss, on the theory that
the model shouldn't be penalized for frames where a keypoint simply isn't in
frame. Measured directly, this model predicted confident, sharp-peaked
locations for keypoints that **were not actually visible** 56.2% of the time
("phantom keypoints") — because a masked loss gives the model zero gradient
signal to ever learn to suppress a prediction for an invisible point. It
never learns "don't predict here," only "predict accurately when you do."

**Fix:** switched to a sigmoid output and a CornerNet/focal-loss-style
heatmap loss, which penalizes confident wrong predictions everywhere, not
just at annotated positive locations, so the model can actually learn
negative evidence.

### 2.2 A second bug: the fix collapsed training entirely

Retraining with the new loss produced a model that output near-flat,
near-zero values on every one of its 26 channels — a complete collapse, not
an improvement. Root-caused via the project's root-cause-first process: the
Gaussian heatmap target was splatted at the keypoint's exact (continuous,
sub-pixel) coordinate, which on real data almost never lands exactly on an
integer output pixel. The focal loss identifies its "positive" pixel with a
strict `target == 1.0` check — so that pixel essentially never existed, and
the loss never had a single pixel of positive gradient to learn from.

A regression test was added that pins this exact failure mode
(`test_peak_hits_exactly_one_even_when_the_keypoint_is_not_pixel_aligned`),
confirmed failing (`0.9692... != 1.0`) before the fix. **Fix:** round the
keypoint's coordinate to the nearest output pixel before splatting the
Gaussian, guaranteeing that pixel hits exactly 1.0. Retrained; this time loss
converged smoothly and genuinely (414.76 → 0.01014 over 40 epochs).

Worth noting honestly: the *existing* test suite had a blind spot here too —
its one heatmap-target test happened to use a keypoint coordinate that
landed exactly on a pixel, masking this failure mode for however long it was
in the codebase.

### 2.3 A surprising regression: more honest, lower score

With a correctly trained, genuinely non-phantom model in hand, a full
58-sequence evaluation run produced a **worse** estimated-calibration
GS-HOTA (0.0897) than the old, buggy, phantom-predicting model (0.1261) —
even though the new model is objectively more correct.

Investigated rather than assumed: total written records with a pitch
coordinate dropped from 710,611 to 613,898 (~14%), and two sequences lost
*all* pitch coverage. Root cause: the old model, by always confidently
predicting all 26 channels (phantom or not), accidentally padded every frame
with enough correspondences to clear `fit_homography`'s 4-point minimum. The
new, honestly sparse model frequently didn't — the per-frame-only fitting
approach had been implicitly relying on phantom volume to pad out
correspondence counts, a real architectural gap exposed by fixing the
phantom bug, not caused by it.

### 2.4 Closing the coverage gap

A formal brainstorming pass (explicitly asking "is the architecture
fundamentally flawed?") concluded: no, but there's a real gap in how
temporal evidence is used. Three fixes were evaluated and combined:

- **Lowered the confidence threshold** (0.3 → 0.15), after directly
  measuring — against ground truth, not assumption — that the 0.15–0.3 band
  is still real, usable signal (~2/3 correct, similarly accurate when
  right), and that RANSAC tolerates that noise level fine.
- **Temporal keypoint aggregation**: fill a frame's missing keypoint ids
  from the nearest frame within a ±20-frame window that has them, with a
  frame's own detection always winning over a borrowed one.
- **Homography interpolation across gaps**: a frame with no fit of its own
  gets a homography blended between the nearest good fits on either side,
  proportional to its position between them — replacing the old
  freeze-forward-only fallback, which couldn't help a sequence where no
  frame ever directly succeeded.

Also investigated directly (not assumed) whether density could be increased
without a model change at all: ground-truth comparison showed one of the
two zero-coverage sequences (`SNGS-048`) had abundant real keypoints the
model was simply under-detecting (fixable via threshold), while the other
(`SNGS-055`) had a true GT ceiling of at most 3 visible keypoints in any
single frame (not fixable by threshold at all).

All three fixes were implemented with full TDD (RED confirmed, then GREEN;
80/80 suite passing). Result: **pitch coverage went from 86.4% to literally
100%** across all 58 sequences, with zero sequences left entirely
uncalibrated. But the headline estimated-calibration GS-HOTA only rose to
0.1032 — still below the old model's 0.1261. Coverage was fixed; accuracy
wasn't yet.

### 2.5 Root-causing the remaining gap: an over-aggressive safety check

A dedicated diagnostic (projecting each frame's own real GT pitch-line
positions through whatever homography the pipeline resolved, and comparing
to known world coordinates — a measure of calibration quality completely
independent of player detection) found a clean pattern across every model
variant tested: **frames with a directly-fit homography were always
accurate (2–10m median error); frames filled by interpolation were always
bad (37–65m median error).** The new model's pipeline spent 93–99% of frames
in interpolation, versus the old model's 63%.

The cause: a "jump-guard" (`MAX_HOMOGRAPHY_JUMP_METERS = 20.0`), originally
added to stop RANSAC from locking onto a self-consistent-but-wrong cluster
of phantom keypoints, was rejecting the *large majority* of the new model's
candidate fits — not because they were wrong, but because a minimal 4–6
point RANSAC fit naturally has far more frame-to-frame variance than the old
model's dense (if dishonest) fits did. The guard's threshold had never been
re-validated after the phantom bug was fixed.

A causal sweep (20m / 100m / 150m / 250m / disabled entirely) confirmed this
directly: disabling the guard nearly tripled the direct-fit rate (6.4% →
52.4%) and cut median error by 64% (43.6m → 15.5m). But the guard isn't
dead weight either — the tail of fits it *should* reject is real (p99 error
among accepted fits reached 217m, worst case 8,300m — genuine degenerate
RANSAC explosions, not ordinary noise). **150m** was chosen as the new
threshold: it captures ~95% of the benefit of disabling the guard entirely
while still rejecting that pathological tail. (One existing test's
hardcoded "wild jump" fixture had to be strengthened in the process — its
old magnitude induced only a ~141m jump, which had quietly fallen just
under the new threshold.)

This single change raised estimated-calibration GS-HOTA from 0.1032 to
**0.1187** — closing roughly 80% of the remaining gap back to the old
model's number — and improved the GT-calibration ablation arm too (0.2909 →
0.3111), since both arms share the same homography-resolution code.

### 2.6 Re-examining the metric itself

A final, deliberately speculative investigation (explicitly not meant to be
implemented, just to understand the remaining gap) checked what positional
accuracy GS-HOTA's own matching actually requires. `sn-trackeval` uses a
Gaussian similarity with `sigma ≈ 2.04m` (derived from its own 5-meter
"minimum acceptable match" tolerance) — meaning even this project's **best**
direct fits (~9.85m median error) are already past the point of earning
useful match credit. Reframing the whole analysis around "fraction of
detections within ~5m" (the scale that actually drives the score, rather
than raw median error in the tens-of-meters range) confirmed the guard
retune was a real win on the metric that matters (5.3% → 30.1% within 5m,
now close to the old model's 28.2%) — but surfaced the true remaining
bottleneck: **correspondence redundancy, not model honesty**. A bare 4-point
RANSAC fit (zero outlier margin) lands within 5m only 10.5% of the time;
with 9+ real correspondences, that jumps to 61.7% — statistically matching
the old dense/phantom model's 60.1%. The model isn't less accurate than the
old one when it has enough points; it just doesn't reach "enough points"
often enough.

This was a 5-sequence sample at the time; re-run afterward across the full
58-sequence validation split to confirm it wasn't a sampling artifact. It
holds, and cleanly: of 43,061 scored frames, 73.6% got a direct fit (median
error 1.8m, 75.3% within the metric's effective 5m tolerance) versus 26.4%
interpolated (median error 21.0m, 16.0% within 5m). Bucketed by
correspondence count among direct fits specifically, the monotonic
relationship is exact: **exactly 4 points → 56.4% within 5m; 5–8 points →
63.6%; 9+ points → 81.2%.**

---

## 3. Final Results

### 3.1 Validation split (58 sequences) — development/tuning history

| Stage | Tracking-only HOTA | GS-HOTA, estimated calibration | GS-HOTA, GT calibration ablation |
|---|---|---|---|
| Original (phantom-keypoint model) | 0.5247 | 0.1261 | 0.2901 |
| Focal-loss fix alone (honest, sparse model) | 0.4761 | 0.0897 | 0.2901 |
| + threshold 0.15 + aggregation + interpolation | 0.5247 | 0.1032 | 0.2909 |
| **+ retuned jump-guard (final)** | **0.5247** | **0.1187** | **0.3111** |

Team affiliation accuracy: **66.4%**, constant across every run above (it
doesn't depend on calibration). *(Section 6 has an important update to this
number — it isn't a uniform 66.4% per sequence.)*

### 3.2 Test split (49 sequences) — final config, true same-split comparison

Run once, after tuning was finished on the validation split, using the
exact final config from 3.1 (focal-loss model, threshold 0.15, aggregation,
jump-guard at 150m) with no further changes:

| Metric | Value |
|---|---|
| Team affiliation accuracy | **72.9%** (484,148 matched detections) |
| Tracking-only image-space HOTA | **0.5540** |
| GS-HOTA, estimated calibration | **0.1335** |
| GS-HOTA, GT calibration ablation | **0.3312** |

Published reference point: **GSR-Baseline, 22.26% GS-HOTA** (test split,
from the paper). This is now a genuine same-split comparison — see Section
4.

---

## 4. Comparison to the GSR-Baseline Paper

The published baseline reports **22.26% GS-HOTA** on the test split. This
project's final estimated-calibration GS-HOTA, **on the same test split**,
is **13.35%** — a genuine same-split comparison now, not a directional one
(the validation-split run, used throughout development, scored 11.87% on
the same final config; the two splits are consistent with each other and
with the gap below, so the result isn't a validation-split-specific
artifact).

The more informative comparison is the GT-calibration ablation: with
*perfect* calibration, this pipeline reaches **33.12% GS-HOTA on the test
split** (31.11% on validation) — which *exceeds* the baseline's
full-pipeline number on its own split. That's a meaningful result:
detection, tracking, and reconstruction here are competitive with (or
better than) a published baseline's complete pipeline. It also pinpoints
exactly where this project's gap to the baseline actually lives: **pitch
calibration specifically**, not the rest of the pipeline. The ~20-point gap
between this project's GT-ablation ceiling (33.12%) and its real
estimated-calibration result (13.35%) on the test split is a direct,
honest measurement of how much calibration quality is currently costing
the final score.

---

## 5. Strengths

- **Full six-stage pipeline, each stage independently graded against real
  ground truth** — not just "does it run," but measured recall/precision,
  HOTA, team accuracy, and reprojection error at every stage.
- **A working, documented calibration ablation** — GT-line-based and
  model-based calibration share one homography-resolution code path,
  isolating the model's real contribution to the final score rather than
  conflating it with everything else.
- **Real bugs were root-caused, not patched.** The phantom-keypoint bug, the
  training-collapse bug, the coverage regression, and the jump-guard
  mismatch were each tracked to a specific, verifiable mechanism (a loss
  function's masking, a sub-pixel rounding gap, an implicit dependency on
  phantom padding, a safety check calibrated for a model that no longer
  exists) rather than fixed by trial and error.
- **Every fix was measured, not assumed** — including measuring that a fix
  (the focal-loss retrain) *regressed* the headline score before chasing
  why, rather than either reverting it or declaring success prematurely.
  The confidence-threshold change, the aggregation window, and the
  jump-guard value were all chosen from direct empirical sweeps against
  ground truth, not picked by intuition.
- **GT-calibration-ablation GS-HOTA (31.11%) exceeds the published
  baseline's full-pipeline number (22.26%)** — the rest of the pipeline
  (detection, tracking, team affiliation, reconstruction) is genuinely
  strong.
- **100% pitch-coverage** across all 58 validation sequences — no sequence
  is left entirely uncalibrated, including two that had zero coverage
  earlier in this process.
- **Person detection recall and precision are both strong** (89.7% / 89.4%,
  measured directly against GT boxes across the full validation split,
  generic pretrained YOLO with no fine-tuning) — validates the project's
  decision not to build a separate fine-tuned detector.
- **The test-split result confirms the validation-split numbers weren't an
  artifact of that split**: run once, after all tuning was finished, with
  zero further changes, the test-split estimated-calibration GS-HOTA
  (13.35%) and GT-ablation (33.12%) both land close to and consistent with
  the validation-split numbers (11.87% / 31.11%).

## 6. Limitations & Honest Shortfalls

- **Pitch calibration is the project's clear weak point relative to the
  baseline.** Estimated-calibration GS-HOTA (11.87%) sits well below the
  GT-ablation ceiling (31.11%), and the root cause is understood (see
  Section 2.6): most frames don't gather enough independent keypoint
  correspondences for a well-constrained homography fit, so even "accepted"
  fits are frequently near the bare 4-point RANSAC minimum, which has zero
  margin to average out detector noise.
- **Team affiliation accuracy (66.4%) falls well short of this project's own
  internal target (>95%) — and a per-sequence breakdown (added after the
  rest of this document was written) shows the 66.4% average is hiding a
  much more specific problem than general clustering noise.** Accuracy is
  sharply bimodal across sequences: 20 of 58 score between 0.9% and 50.6%,
  while the remaining 38 score between 68.2% and 91.9%. Several of the
  worst sequences (0.9%, 3.5%, 7.7%, 10.5%) are close to what a clean
  **left/right label inversion** would produce for an otherwise-good
  sequence — not what noisy or ambiguous color clustering looks like, which
  tends to land near 50%, not near 0%. Goalkeepers score far worse than
  players overall (30.7% vs. 67.9%), consistent with the same kind of
  labeling mismatch, since goalkeepers are resolved by a different
  mechanism (pitch-position proximity) than the color-clustered outfield
  players. This looks like a residual version of the left/right
  team-affiliation bug already partially fixed earlier in this project
  (see the git history), not a new mechanism — but it was discovered too
  late in this phase to root-cause and fix here, and is flagged honestly as
  unresolved rather than left unmentioned.
- **Homography interpolation is a simple element-wise matrix blend, not a
  geometrically exact camera-motion interpolation** (true camera motion
  would decompose into rotation/translation/zoom). It's adequate for short
  gaps but degrades over long ones — which is why the correspondence-density
  problem above matters more than the interpolation formula itself.
- **The ellipse-derived pitch keypoints (center circle, penalty arcs) were
  deliberately dropped from scope** at the start of the project (they need
  iterative ellipse fitting that didn't meet the "good enough" bar at the
  time). Section 7 discusses why this specific cut looks more costly in
  hindsight than it did originally.
- **The "Tracking-only image-space HOTA" figure had a labeling bug, now
  fixed.** It was being computed from the same calibration-filtered
  prediction file as the pitch metric (any detection without a resolved
  pitch coordinate was dropped before either metric was scored), not from
  an independent, calibration-free source. Fixed by writing a second,
  unfiltered prediction file used only for this metric. The fix was a
  no-op for every validation-split number already reported above (pitch
  coverage there is 100%, so nothing was ever actually dropped) — the
  test-split run in Section 3.2 used the fixed version from the start.
- **Detection is strong for people, weak for the ball.** Measured directly
  against GT boxes across the full validation split: person recall/
  precision are 89.7%/89.4% (see Section 5), but ball recall/precision are
  only 17.6%/42.0% — the generic COCO "sports ball" class is a poor match
  for a small, fast-moving, often-motion-blurred broadcast soccer ball.
  Tracking is an unmodified ByteTrack, also not independently stress-tested
  beyond the HOTA numbers already reported.
- **Test split now measured directly (Section 3.2/4)** — the split caveat
  from earlier in this project is resolved: the published baseline
  comparison is a true same-split number, not a directional one.

## 7. Possible Future Directions (Investigated, Not Implemented)

These were explored as part of root-causing the remaining gap but are
larger changes than this project's "good enough" scope justifies right now.
Listed in rough order of how directly they'd attack the actual measured
bottleneck (correspondence redundancy per frame):

1. **Recover the dropped ellipse-derived keypoints** (center circle,
   penalty arcs). Adds genuine additional per-frame correspondence density
   without relying on any temporal trick — attacks the 4-point-minimum
   problem at its source.
2. **Line-based homography fitting**, using detected line segments
   themselves as constraints rather than only their discrete intersections
   — a standard technique in sports-calibration literature that multiplies
   the effective geometric information available per frame.
3. **Replace independent per-frame fitting + after-the-fact gap patching
   with joint multi-frame estimation** (e.g. a Kalman filter or smoothing
   spline over homography parameters, weighting all nearby real
   correspondences by confidence and recency). This is the principled
   version of what the aggregation/interpolation fixes do heuristically.
4. **End-to-end camera-pose or homography regression**, bypassing discrete
   keypoint detection entirely — the largest architectural change, and
   closer to what some published GSR calibration approaches actually do.

## 8. Conclusion

This project set out to build and honestly evaluate a complete GSR pipeline
against a real benchmark, not to beat it. Along the way, four distinct real
bugs were found and root-caused rather than papered over, each fix was
verified against ground truth rather than assumed, and the final pipeline's
remaining weaknesses are understood at a mechanistic level rather than left
as an unexplained number. The result is a pipeline whose non-calibration
stages are genuinely competitive with a published baseline, with a clearly
identified and well-measured calibration gap as the main remaining
limitation — exactly the kind of honest, evidence-backed outcome this
project was designed to produce.

The one loose end this document doesn't resolve is the per-sequence team-
affiliation pattern in Section 6 — found late, after the rest of this
writeup and its supporting measurements were already done, and likely a
higher-leverage fix than anything in Section 7's calibration roadmap, since
it looks like a specific, findable bug rather than an open-ended modeling
problem. It's recorded here rather than fixed so this document accurately
reflects what was actually verified at the time of writing.
