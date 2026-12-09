# Face readability — automated check (no humans involved)

Substitute for **one** question the human study asked: does the rendered face land
nearest to the intended emotion's expression? It is not a readability measurement and
must not be cited as one (REPORT §8, D53).

## Arm A — archetypes vs FACS prototypes

Archetypes landing nearest their own prototype: **100%** (7/7)

| archetype | nearest prototype | cosine | correct |
|---|---|---|---|
| joy | joy | 0.994 | yes |
| sadness | sadness | 0.986 | yes |
| anger | anger | 0.995 | yes |
| fear | fear | 0.997 | yes |
| surprise | surprise | 0.995 | yes |
| disgust | disgust | 0.998 | yes |
| neutral | neutral | 1.0 | yes |

Most confusable authored pairs (cosine over expressive parameters):

| pair | authored cosine | prototype cosine |
|---|---|---|
| fear/surprise | 0.871 | 0.875 |
| anger/disgust | 0.721 | 0.732 |
| joy/surprise | 0.339 | 0.231 |
| sadness/disgust | 0.33 | 0.198 |
| sadness/fear | 0.214 | 0.183 |

## Arm B — the study's 30 items replayed through the serving path

Face reads as the emotion it was blended from, for a coherent label: **22/30** items (73%).

| failure type | what it means | items |
|---|---|---|
| `modulation_shift` | valence/arousal moved the face off its own blend | 2 → 6, 20 |
| `blend_off_argmax` | the blend leans to a different archetype than the top label | 4 → 5, 10, 15, 27 |
| `label_mismatch` | a text the annotators called negative was read as positive: the face is faithful to a label nobody asked for | 2 → 19, 21 |
| smile on negative valence | valence < −0.2 and mouth_corner > 0.1 | 0 → — |

| item | expected | top archetype | share | val | mouth | brow | eyes | blend → face | kind |
|---|---|---|---|---|---|---|---|---|---|
| 1 | admiration | joy | 0.906 | 0.686 | 1.0 | 0.001 | 0.099 | joy → joy | ok |
| 2 | admiration | joy | 0.963 | 0.826 | 1.0 | 0.001 | 0.123 | joy → joy | ok |
| 3 | admiration|amusement | joy | 0.956 | 0.807 | 1.0 | 0.001 | 0.146 | joy → joy | ok |
| 4 | amusement | joy | 0.9 | 0.823 | 1.0 | 0.003 | 0.158 | joy → joy | ok |
| 5 | anger | neutral | 0.521 | -0.553 | -0.474 | 0.29 | 0.151 | anger → anger | blend_off_argmax |
| 6 | anger | neutral | 0.532 | -0.195 | -0.216 | 0.164 | 0.207 | anger → fear | modulation_shift |
| 7 | annoyance | surprise | 0.419 | 0.021 | -0.059 | 0.131 | 0.434 | surprise → surprise | ok |
| 8 | annoyance | neutral | 0.317 | -0.015 | -0.22 | 0.134 | 0.072 | anger → anger | ok |
| 9 | approval | joy | 0.799 | 0.406 | 0.795 | 0.075 | 0.128 | joy → joy | ok |
| 10 | approval | neutral | 0.786 | 0.041 | 0.172 | 0.004 | -0.011 | joy → joy | blend_off_argmax |
| 11 | admiration|caring | joy | 0.912 | 0.87 | 1.0 | -0.002 | 0.125 | joy → joy | ok |
| 12 | admiration|caring|optimism | joy | 0.947 | 0.757 | 1.0 | 0.003 | 0.117 | joy → joy | ok |
| 13 | confusion | surprise | 0.572 | -0.13 | -0.016 | 0.032 | 0.503 | surprise → surprise | ok |
| 14 | confusion | surprise | 0.519 | 0.071 | 0.069 | 0.011 | 0.459 | surprise → surprise | ok |
| 15 | curiosity|desire | neutral | 0.503 | 0.218 | 0.269 | 0.005 | 0.274 | surprise → surprise | blend_off_argmax |
| 16 | curiosity | surprise | 0.753 | 0.123 | 0.127 | 0.008 | 0.733 | surprise → surprise | ok |
| 17 | desire|love | joy | 0.942 | 0.878 | 1.0 | 0.0 | 0.141 | joy → joy | ok |
| 18 | desire | joy | 0.893 | 0.81 | 1.0 | -0.001 | 0.103 | joy → joy | ok |
| 19 | disappointment | neutral | 0.601 | 0.317 | 0.303 | 0.002 | 0.079 | joy → joy | label_mismatch |
| 20 | disappointment | neutral | 0.752 | -0.136 | -0.172 | 0.03 | -0.04 | anger → sadness | modulation_shift |
| 21 | annoyance|disappointment|disapproval | neutral | 0.727 | 0.209 | 0.141 | 0.044 | 0.02 | joy → joy | label_mismatch |
| 22 | disapproval|neutral | anger | 0.407 | -0.25 | -0.373 | 0.254 | 0.454 | fear → fear | ok |
| 23 | disgust | disgust | 0.475 | -0.754 | -0.728 | 0.323 | 0.178 | disgust → disgust | ok |
| 24 | annoyance|disgust | disgust | 0.464 | -0.811 | -0.765 | 0.338 | 0.175 | disgust → disgust | ok |
| 25 | embarrassment | disgust | 0.417 | -0.488 | -0.462 | 0.347 | -0.027 | disgust → disgust | ok |
| 26 | embarrassment | fear | 0.284 | -0.67 | -0.599 | 0.207 | 0.396 | fear → fear | ok |
| 27 | excitement|neutral | neutral | 0.666 | 0.406 | 0.398 | 0.005 | 0.062 | joy → joy | blend_off_argmax |
| 28 | excitement | joy | 0.864 | 0.713 | 1.0 | 0.001 | 0.156 | joy → joy | ok |
| 29 | admiration|fear | fear | 0.822 | -0.44 | -0.477 | 0.118 | 0.78 | fear → fear | ok |
| 30 | fear | fear | 0.86 | -0.662 | -0.572 | 0.13 | 0.818 | fear → fear | ok |
