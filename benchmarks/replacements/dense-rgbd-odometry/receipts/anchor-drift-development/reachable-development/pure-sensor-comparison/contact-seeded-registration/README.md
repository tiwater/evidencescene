# Registering object surfaces from articulated-hand proposals

The 60 previously opened transfer tracks use the same source and target ranges, RGB, masks, hand observations and primary trajectories as the hand-motion diagnostic. The experiment uses palm, fingertip, distal-joint, proximal-joint and full-hand transforms as starting guesses. Every rotation is also tried with translation initialized from measured object surfaces. A centered identity rotation supplies another starting point.

On CUDA, five weighted rigid alignment steps match object measurements in both directions using position and color. The fit and validation use separate image cells in both frames. Competing explanations with different rotations or translations can veto publication. The second variant also requires two primary source frames, separated by at least three observations, to agree. Each accepted output retains its source identifiers. Both rules preserve existing flow additions and every primary output.

[Source and synthetic motion and appearance checks](../../../moving-camera/native-development/shared-start-errors/contact_seeded_registration.py) · [Hand-observation evidence](../contact-motion-observability/)

All 129 tested source–target pairs failed the independent foreground-surface check. Neither variant issued a new pose beyond measured flow. Both synthetic CUDA checks passed. Even when the hand supplied a starting rotation, the observed object surfaces did not support these fits. [Surface scores](surface/transfer-scores.json) · [Two-source scores](two-anchors/transfer-scores.json)
