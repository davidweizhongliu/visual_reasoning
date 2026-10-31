# Body actions (boxing, bouldering)

## Questions in train-77

| Q | Task | Type | Question (abridged) | Coverage (one run, any arm) | Arms that covered it |
|---|---|---|---|---|---|
| 6 | bouldering | numeric | How many times does the climber's hands or feet touch the lit holds? | within 1 (bare) | bare |
| 7 | bouldering | numeric | What's the maximum number of touches the climber's hands or feet make to a single lit holds? | within 1 (bare) | bare, expanding, fixed, protocol_v1 |
| 8 | boxing | numeric | How many punches does the boxer with red and white gloves throw? | within 1 (protocol_v1) | protocol_v1 |

## Assigned harness

Covered by bare or protocol arms (boxing Q8 within 1, bouldering Q6/Q7 within 1).

## Diagnoses and design notes

- **Boxing**: counting punches is a quick-events problem with actor attribution (which boxer). On the
  held-out VSTAT boxing MCQs, the expanding harness with an RTMPose pose model scored 5/6 against Astra's
  2/6 (bare and fixed were not run on those six).
- **Bouldering**: a hold "used" is not the same as a hold covered in 2D - a foot can occlude a lit hold
  without touching it (raised by the user); a 2D measurement layer cannot settle contact. Needs either
  careful frame review or a 3D/contact cue.

## Next steps

Exact answers for the near misses; pose-based punch candidates with per-boxer attribution if needed.
