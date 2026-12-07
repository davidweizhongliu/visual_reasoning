## Confirmatory tests (exact two-sided McNemar on exact correctness, pooled 444, alpha 0.05)

| ID | Model | Comparison | Exact A → B | Only A right | Only B right | p |
|---|---|---|---|---|---|---|
| C3 | DeepSeek | Text vs Video plan | 48.6 → 45.0 | 51 | 35 | 0.105 |
| C1 | Sol | Text vs Overlay | 72.1 → 70.9 | 24 | 19 | 0.542 |
| C2 | Argon | Text vs Overlay | 59.2 → 64.6 | 37 | 61 | 0.020 |

## Secondary tests (pooled 444; score = MCQ exact, numeric MRA; difference = B − A)

| Model | A | B | A | B | B − A | 95% CI | p (perm.) | p (Holm) | McNemar exact: only A / only B, p |
|---|---|---|---|---|---|---|---|---|---|
| DeepSeek | Bare | Text | 47.8 | 51.9 | +4.1 | [+0.0, +8.2] | 0.050 | 0.349 | 39 / 60, 0.044 |
| DeepSeek | Bare | Overlay | 47.8 | 48.4 | +0.6 | [-3.6, +4.8] | 0.783 | 1.000 | 47 / 53, 0.617 |
| DeepSeek | Bare | Flat tools | 47.8 | 49.7 | +1.9 | [-2.2, +6.0] | 0.379 | 1.000 | 46 / 52, 0.614 |
| DeepSeek | Bare | Video plan | 47.8 | 49.0 | +1.2 | [-2.8, +5.1] | 0.569 | 1.000 | 41 / 46, 0.668 |
| DeepSeek | Text | Overlay | 51.9 | 48.4 | -3.5 | [-7.8, +0.8] | 0.112 | 0.670 | 61 / 46, 0.176 |
| DeepSeek | Text | Flat tools | 51.9 | 49.7 | -2.2 | [-6.4, +1.9] | 0.295 | 1.000 | 59 / 44, 0.167 |
| DeepSeek | Text | Video plan | 51.9 | 49.0 | -3.0 | [-6.8, +0.9] | 0.139 | 0.693 | 51 / 35, 0.105 |
| Sol | Bare | Text | 71.8 | 74.3 | +2.5 | [-0.8, +5.7] | 0.138 | 0.829 | 27 / 42, 0.091 |
| Sol | Bare | Overlay | 71.8 | 73.4 | +1.6 | [-1.6, +4.8] | 0.332 | 1.000 | 30 / 40, 0.282 |
| Sol | Bare | Flat tools | 71.8 | 72.2 | +0.4 | [-2.8, +3.6] | 0.827 | 1.000 | 29 / 33, 0.704 |
| Sol | Bare | Video plan | 71.8 | 73.1 | +1.3 | [-1.7, +4.3] | 0.394 | 1.000 | 24 / 33, 0.289 |
| Sol | Text | Overlay | 74.3 | 73.4 | -0.9 | [-3.5, +1.8] | 0.547 | 1.000 | 24 / 19, 0.542 |
| Sol | Text | Flat tools | 74.3 | 72.2 | -2.1 | [-4.7, +0.5] | 0.114 | 0.800 | 25 / 14, 0.108 |
| Sol | Text | Video plan | 74.3 | 73.1 | -1.2 | [-3.8, +1.5] | 0.398 | 1.000 | 25 / 19, 0.451 |
| Argon | Bare | Text | 61.8 | 64.4 | +2.6 | [-1.7, +6.8] | 0.244 | 0.732 | 52 / 56, 0.773 |
| Argon | Bare | Overlay | 61.8 | 68.6 | +6.7 | [+2.1, +11.5] | 0.005 | 0.033 | 50 / 78, 0.017 |
| Argon | Bare | Flat tools | 61.8 | 68.6 | +6.8 | [+2.6, +11.2] | 0.002 | 0.016 | 43 / 69, 0.018 |
| Argon | Bare | Video plan | 61.8 | 67.2 | +5.4 | [+0.9, +9.8] | 0.017 | 0.087 | 48 / 70, 0.053 |
| Argon | Overlay | Text | 68.6 | 64.4 | -4.2 | [-8.3, -0.1] | 0.046 | 0.184 | 61 / 37, 0.020 |
| Argon | Overlay | Flat tools | 68.6 | 68.6 | +0.1 | [-4.2, +4.3] | 0.984 | 1.000 | 53 / 51, 0.922 |
| Argon | Overlay | Video plan | 68.6 | 67.2 | -1.4 | [-5.6, +2.8] | 0.531 | 1.000 | 54 / 48, 0.621 |

## Per set (descriptive, no correction; same statistics)

| Model | A vs B | Row | A | B | B − A | 95% CI | p (perm.) | McNemar exact p |
|---|---|---|---|---|---|---|---|---|
| DeepSeek | Bare vs Text | VI (144) | 22.9 | 25.7 | +2.8 | [-4.2, +9.7] | 0.556 | 0.557 |
| DeepSeek | Bare vs Text | VI perception (33) | 21.2 | 36.4 | +15.2 | [-3.0, +33.3] | 0.226 | 0.227 |
| DeepSeek | Bare vs Text | YT numeric (100) | 43.7 | 50.3 | +6.6 | [-2.2, +15.5] | 0.160 | 0.099 |
| DeepSeek | Bare vs Text | YT MCQ (100) | 69.0 | 72.0 | +3.0 | [-5.0, +11.0] | 0.609 | 0.607 |
| DeepSeek | Bare vs Text | Self-recorded (100) | 66.5 | 71.2 | +4.7 | [-4.9, +14.1] | 0.354 | 0.572 |
| DeepSeek | Bare vs Text | VSTAT pooled (300) | 59.7 | 64.5 | +4.8 | [-0.3, +9.9] | 0.068 | 0.060 |
| DeepSeek | Bare vs Overlay | VI (144) | 22.9 | 23.6 | +0.7 | [-6.2, +7.6] | 1.000 | 1.000 |
| DeepSeek | Bare vs Overlay | VI perception (33) | 21.2 | 27.3 | +6.1 | [-9.1, +21.2] | 0.726 | 0.727 |
| DeepSeek | Bare vs Overlay | YT numeric (100) | 43.7 | 44.8 | +1.1 | [-8.3, +10.6] | 0.836 | 0.711 |
| DeepSeek | Bare vs Overlay | YT MCQ (100) | 69.0 | 72.0 | +3.0 | [-6.0, +12.0] | 0.665 | 0.664 |
| DeepSeek | Bare vs Overlay | Self-recorded (100) | 66.5 | 64.1 | -2.4 | [-10.5, +5.5] | 0.581 | 1.000 |
| DeepSeek | Bare vs Overlay | VSTAT pooled (300) | 59.7 | 60.3 | +0.6 | [-4.6, +5.6] | 0.838 | 0.640 |
| DeepSeek | Bare vs Flat tools | VI (144) | 22.9 | 22.2 | -0.7 | [-6.9, +5.6] | 1.000 | 1.000 |
| DeepSeek | Bare vs Flat tools | VI perception (33) | 21.2 | 18.2 | -3.0 | [-15.2, +9.1] | 1.000 | 1.000 |
| DeepSeek | Bare vs Flat tools | YT numeric (100) | 43.7 | 48.0 | +4.3 | [-4.4, +13.0] | 0.356 | 0.845 |
| DeepSeek | Bare vs Flat tools | YT MCQ (100) | 69.0 | 70.0 | +1.0 | [-8.0, +11.0] | 1.000 | 1.000 |
| DeepSeek | Bare vs Flat tools | Self-recorded (100) | 66.5 | 70.6 | +4.1 | [-4.8, +13.2] | 0.384 | 0.557 |
| DeepSeek | Bare vs Flat tools | VSTAT pooled (300) | 59.7 | 62.9 | +3.1 | [-2.2, +8.5] | 0.247 | 0.489 |
| DeepSeek | Bare vs Video plan | VI (144) | 22.9 | 20.1 | -2.8 | [-9.0, +4.2] | 0.542 | 0.541 |
| DeepSeek | Bare vs Video plan | VI perception (33) | 21.2 | 24.2 | +3.0 | [-12.1, +18.2] | 1.000 | 1.000 |
| DeepSeek | Bare vs Video plan | YT numeric (100) | 43.7 | 49.3 | +5.6 | [-3.1, +14.0] | 0.208 | 0.327 |
| DeepSeek | Bare vs Video plan | YT MCQ (100) | 69.0 | 75.0 | +6.0 | [-2.0, +14.0] | 0.210 | 0.210 |
| DeepSeek | Bare vs Video plan | Self-recorded (100) | 66.5 | 64.1 | -2.4 | [-11.4, +6.5] | 0.613 | 0.664 |
| DeepSeek | Bare vs Video plan | VSTAT pooled (300) | 59.7 | 62.8 | +3.1 | [-1.7, +8.0] | 0.223 | 0.314 |
| DeepSeek | Text vs Overlay | VI (144) | 25.7 | 23.6 | -2.1 | [-9.7, +5.6] | 0.729 | 0.728 |
| DeepSeek | Text vs Overlay | VI perception (33) | 36.4 | 27.3 | -9.1 | [-27.3, +9.1] | 0.549 | 0.549 |
| DeepSeek | Text vs Overlay | YT numeric (100) | 50.3 | 44.8 | -5.5 | [-14.0, +2.9] | 0.222 | 0.265 |
| DeepSeek | Text vs Overlay | YT MCQ (100) | 72.0 | 72.0 | +0.0 | [-8.0, +8.0] | 1.000 | 1.000 |
| DeepSeek | Text vs Overlay | Self-recorded (100) | 71.2 | 64.1 | -7.1 | [-17.2, +3.0] | 0.182 | 0.458 |
| DeepSeek | Text vs Overlay | VSTAT pooled (300) | 64.5 | 60.3 | -4.2 | [-9.4, +0.9] | 0.114 | 0.201 |
| DeepSeek | Text vs Flat tools | VI (144) | 25.7 | 22.2 | -3.5 | [-9.7, +2.8] | 0.405 | 0.405 |
| DeepSeek | Text vs Flat tools | VI perception (33) | 36.4 | 18.2 | -18.2 | [-33.3, -3.0] | 0.070 | 0.070 |
| DeepSeek | Text vs Flat tools | YT numeric (100) | 50.3 | 48.0 | -2.3 | [-11.1, +6.5] | 0.628 | 0.215 |
| DeepSeek | Text vs Flat tools | YT MCQ (100) | 72.0 | 70.0 | -2.0 | [-10.0, +6.0] | 0.814 | 0.815 |
| DeepSeek | Text vs Flat tools | Self-recorded (100) | 71.2 | 70.6 | -0.6 | [-10.5, +9.4] | 0.922 | 1.000 |
| DeepSeek | Text vs Flat tools | VSTAT pooled (300) | 64.5 | 62.9 | -1.6 | [-7.0, +3.6] | 0.552 | 0.314 |
| DeepSeek | Text vs Video plan | VI (144) | 25.7 | 20.1 | -5.6 | [-11.8, +0.7] | 0.134 | 0.134 |
| DeepSeek | Text vs Video plan | VI perception (33) | 36.4 | 24.2 | -12.1 | [-24.2, -3.0] | 0.125 | 0.125 |
| DeepSeek | Text vs Video plan | YT numeric (100) | 50.3 | 49.3 | -1.0 | [-9.9, +7.6] | 0.840 | 0.557 |
| DeepSeek | Text vs Video plan | YT MCQ (100) | 72.0 | 75.0 | +3.0 | [-4.0, +11.0] | 0.608 | 0.607 |
| DeepSeek | Text vs Video plan | Self-recorded (100) | 71.2 | 64.1 | -7.1 | [-15.7, +1.3] | 0.121 | 0.210 |
| DeepSeek | Text vs Video plan | VSTAT pooled (300) | 64.5 | 62.8 | -1.7 | [-6.6, +3.0] | 0.502 | 0.382 |
| Sol | Bare vs Text | VI (144) | 41.0 | 37.5 | -3.5 | [-11.1, +4.2] | 0.473 | 0.473 |
| Sol | Bare vs Text | VI perception (33) | 36.4 | 33.3 | -3.0 | [-21.2, +15.2] | 1.000 | 1.000 |
| Sol | Bare vs Text | YT numeric (100) | 84.7 | 87.0 | +2.3 | [-2.9, +7.8] | 0.428 | 0.359 |
| Sol | Bare vs Text | YT MCQ (100) | 84.0 | 91.0 | +7.0 | [+2.0, +12.0] | 0.016 | 0.016 |
| Sol | Bare vs Text | Self-recorded (100) | 91.0 | 97.8 | +6.8 | [+1.1, +13.0] | 0.031 | 0.039 |
| Sol | Bare vs Text | VSTAT pooled (300) | 86.6 | 91.9 | +5.4 | [+2.3, +8.6] | <0.001 | 0.002 |
| Sol | Bare vs Overlay | VI (144) | 41.0 | 39.6 | -1.4 | [-9.0, +6.2] | 0.859 | 0.860 |
| Sol | Bare vs Overlay | VI perception (33) | 36.4 | 39.4 | +3.0 | [-15.2, +21.2] | 1.000 | 1.000 |
| Sol | Bare vs Overlay | YT numeric (100) | 84.7 | 86.5 | +1.8 | [-3.1, +6.9] | 0.516 | 0.481 |
| Sol | Bare vs Overlay | YT MCQ (100) | 84.0 | 85.0 | +1.0 | [-5.0, +7.0] | 1.000 | 1.000 |
| Sol | Bare vs Overlay | Self-recorded (100) | 91.0 | 97.5 | +6.5 | [+1.4, +12.0] | 0.020 | 0.065 |
| Sol | Bare vs Overlay | VSTAT pooled (300) | 86.6 | 89.7 | +3.1 | [+0.0, +6.3] | 0.056 | 0.073 |
| Sol | Bare vs Flat tools | VI (144) | 41.0 | 38.2 | -2.8 | [-9.7, +4.2] | 0.572 | 0.572 |
| Sol | Bare vs Flat tools | VI perception (33) | 36.4 | 39.4 | +3.0 | [-15.2, +21.2] | 1.000 | 1.000 |
| Sol | Bare vs Flat tools | YT numeric (100) | 84.7 | 83.6 | -1.1 | [-5.0, +2.8] | 0.631 | 1.000 |
| Sol | Bare vs Flat tools | YT MCQ (100) | 84.0 | 87.0 | +3.0 | [-3.0, +10.0] | 0.548 | 0.549 |
| Sol | Bare vs Flat tools | Self-recorded (100) | 91.0 | 94.8 | +3.8 | [-2.1, +10.0] | 0.235 | 0.227 |
| Sol | Bare vs Flat tools | VSTAT pooled (300) | 86.6 | 88.5 | +1.9 | [-1.3, +5.1] | 0.258 | 0.229 |
| Sol | Bare vs Video plan | VI (144) | 41.0 | 39.6 | -1.4 | [-7.6, +4.9] | 0.832 | 0.832 |
| Sol | Bare vs Video plan | VI perception (33) | 36.4 | 39.4 | +3.0 | [-12.1, +18.2] | 1.000 | 1.000 |
| Sol | Bare vs Video plan | YT numeric (100) | 84.7 | 85.8 | +1.1 | [-3.6, +6.3] | 0.697 | 0.607 |
| Sol | Bare vs Video plan | YT MCQ (100) | 84.0 | 87.0 | +3.0 | [-2.0, +8.0] | 0.455 | 0.453 |
| Sol | Bare vs Video plan | Self-recorded (100) | 91.0 | 94.8 | +3.8 | [-2.6, +10.3] | 0.268 | 0.267 |
| Sol | Bare vs Video plan | VSTAT pooled (300) | 86.6 | 89.2 | +2.6 | [-0.5, +5.9] | 0.110 | 0.090 |
| Sol | Text vs Overlay | VI (144) | 37.5 | 39.6 | +2.1 | [-4.2, +8.3] | 0.664 | 0.664 |
| Sol | Text vs Overlay | VI perception (33) | 33.3 | 39.4 | +6.1 | [-9.1, +21.2] | 0.688 | 0.688 |
| Sol | Text vs Overlay | YT numeric (100) | 87.0 | 86.5 | -0.5 | [-5.2, +4.3] | 0.872 | 1.000 |
| Sol | Text vs Overlay | YT MCQ (100) | 91.0 | 85.0 | -6.0 | [-12.0, -1.0] | 0.072 | 0.070 |
| Sol | Text vs Overlay | Self-recorded (100) | 97.8 | 97.5 | -0.3 | [-3.3, +2.7] | 1.000 | 1.000 |
| Sol | Text vs Overlay | VSTAT pooled (300) | 91.9 | 89.7 | -2.3 | [-4.9, +0.3] | 0.093 | 0.134 |
| Sol | Text vs Flat tools | VI (144) | 37.5 | 38.2 | +0.7 | [-5.6, +6.9] | 1.000 | 1.000 |
| Sol | Text vs Flat tools | VI perception (33) | 33.3 | 39.4 | +6.1 | [-6.1, +18.2] | 0.625 | 0.625 |
| Sol | Text vs Flat tools | YT numeric (100) | 87.0 | 83.6 | -3.4 | [-8.1, +0.6] | 0.139 | 0.180 |
| Sol | Text vs Flat tools | YT MCQ (100) | 91.0 | 87.0 | -4.0 | [-9.0, +0.0] | 0.220 | 0.219 |
| Sol | Text vs Flat tools | Self-recorded (100) | 97.8 | 94.8 | -3.0 | [-7.0, +0.0] | 0.248 | 0.250 |
| Sol | Text vs Flat tools | VSTAT pooled (300) | 91.9 | 88.5 | -3.5 | [-6.0, -1.2] | 0.004 | 0.008 |
| Sol | Text vs Video plan | VI (144) | 37.5 | 39.6 | +2.1 | [-4.2, +8.3] | 0.663 | 0.664 |
| Sol | Text vs Video plan | VI perception (33) | 33.3 | 39.4 | +6.1 | [-9.1, +21.2] | 0.687 | 0.688 |
| Sol | Text vs Video plan | YT numeric (100) | 87.0 | 85.8 | -1.2 | [-6.3, +3.8] | 0.671 | 0.791 |
| Sol | Text vs Video plan | YT MCQ (100) | 91.0 | 87.0 | -4.0 | [-9.0, +0.0] | 0.220 | 0.219 |
| Sol | Text vs Video plan | Self-recorded (100) | 97.8 | 94.8 | -3.0 | [-7.0, +0.0] | 0.248 | 0.250 |
| Sol | Text vs Video plan | VSTAT pooled (300) | 91.9 | 89.2 | -2.7 | [-5.3, -0.2] | 0.038 | 0.093 |
| Argon | Bare vs Text | VI (144) | 41.0 | 46.5 | +5.6 | [-2.1, +13.9] | 0.243 | 0.243 |
| Argon | Bare vs Text | VI perception (33) | 39.4 | 39.4 | +0.0 | [-12.1, +12.1] | 1.000 | 1.000 |
| Argon | Bare vs Text | YT numeric (100) | 62.3 | 68.2 | +5.9 | [-2.6, +14.6] | 0.194 | 1.000 |
| Argon | Bare vs Text | YT MCQ (100) | 73.0 | 72.0 | -1.0 | [-9.0, +7.0] | 1.000 | 1.000 |
| Argon | Bare vs Text | Self-recorded (100) | 80.2 | 78.7 | -1.5 | [-10.4, +7.5] | 0.742 | 0.832 |
| Argon | Bare vs Text | VSTAT pooled (300) | 71.8 | 73.0 | +1.1 | [-3.9, +6.0] | 0.663 | 0.724 |
| Argon | Bare vs Overlay | VI (144) | 41.0 | 51.4 | +10.4 | [+1.4, +19.4] | 0.039 | 0.040 |
| Argon | Bare vs Overlay | VI perception (33) | 39.4 | 42.4 | +3.0 | [-15.2, +24.2] | 1.000 | 1.000 |
| Argon | Bare vs Overlay | YT numeric (100) | 62.3 | 71.5 | +9.2 | [-0.2, +18.7] | 0.060 | 0.392 |
| Argon | Bare vs Overlay | YT MCQ (100) | 73.0 | 78.0 | +5.0 | [-4.0, +14.0] | 0.405 | 0.405 |
| Argon | Bare vs Overlay | Self-recorded (100) | 80.2 | 80.9 | +0.7 | [-8.6, +10.2] | 0.896 | 0.839 |
| Argon | Bare vs Overlay | VSTAT pooled (300) | 71.8 | 76.8 | +5.0 | [-0.5, +10.4] | 0.075 | 0.182 |
| Argon | Bare vs Flat tools | VI (144) | 41.0 | 45.8 | +4.9 | [-3.5, +13.2] | 0.324 | 0.324 |
| Argon | Bare vs Flat tools | VI perception (33) | 39.4 | 42.4 | +3.0 | [-12.1, +18.2] | 1.000 | 1.000 |
| Argon | Bare vs Flat tools | YT numeric (100) | 62.3 | 69.3 | +7.0 | [-2.9, +17.1] | 0.181 | 0.875 |
| Argon | Bare vs Flat tools | YT MCQ (100) | 73.0 | 81.0 | +8.0 | [+0.0, +16.0] | 0.078 | 0.077 |
| Argon | Bare vs Flat tools | Self-recorded (100) | 80.2 | 88.4 | +8.2 | [+0.2, +16.7] | 0.063 | 0.064 |
| Argon | Bare vs Flat tools | VSTAT pooled (300) | 71.8 | 79.6 | +7.7 | [+2.7, +12.7] | 0.003 | 0.037 |
| Argon | Bare vs Video plan | VI (144) | 41.0 | 43.1 | +2.1 | [-6.2, +10.4] | 0.750 | 0.749 |
| Argon | Bare vs Video plan | VI perception (33) | 39.4 | 54.5 | +15.2 | [+0.0, +30.3] | 0.127 | 0.125 |
| Argon | Bare vs Video plan | YT numeric (100) | 62.3 | 70.0 | +7.7 | [-1.4, +16.7] | 0.107 | 0.511 |
| Argon | Bare vs Video plan | YT MCQ (100) | 73.0 | 80.0 | +7.0 | [+0.0, +15.0] | 0.118 | 0.118 |
| Argon | Bare vs Video plan | Self-recorded (100) | 80.2 | 86.4 | +6.2 | [-3.4, +16.0] | 0.240 | 0.248 |
| Argon | Bare vs Video plan | VSTAT pooled (300) | 71.8 | 78.8 | +7.0 | [+1.9, +12.1] | 0.008 | 0.042 |
| Argon | Overlay vs Text | VI (144) | 51.4 | 46.5 | -4.9 | [-12.5, +2.1] | 0.266 | 0.265 |
| Argon | Overlay vs Text | VI perception (33) | 42.4 | 39.4 | -3.0 | [-21.2, +15.2] | 1.000 | 1.000 |
| Argon | Overlay vs Text | YT numeric (100) | 71.5 | 68.2 | -3.3 | [-11.0, +4.7] | 0.431 | 0.265 |
| Argon | Overlay vs Text | YT MCQ (100) | 78.0 | 72.0 | -6.0 | [-14.0, +2.0] | 0.238 | 0.238 |
| Argon | Overlay vs Text | Self-recorded (100) | 80.9 | 78.7 | -2.2 | [-11.2, +6.9] | 0.672 | 0.523 |
| Argon | Overlay vs Text | VSTAT pooled (300) | 76.8 | 73.0 | -3.8 | [-8.7, +1.0] | 0.127 | 0.053 |
| Argon | Overlay vs Flat tools | VI (144) | 51.4 | 45.8 | -5.6 | [-14.6, +2.8] | 0.269 | 0.268 |
| Argon | Overlay vs Flat tools | VI perception (33) | 42.4 | 42.4 | +0.0 | [-15.2, +15.2] | 1.000 | 1.000 |
| Argon | Overlay vs Flat tools | YT numeric (100) | 71.5 | 69.3 | -2.2 | [-9.9, +5.9] | 0.615 | 0.557 |
| Argon | Overlay vs Flat tools | YT MCQ (100) | 78.0 | 81.0 | +3.0 | [-6.0, +12.0] | 0.663 | 0.664 |
| Argon | Overlay vs Flat tools | Self-recorded (100) | 80.9 | 88.4 | +7.5 | [+0.1, +15.4] | 0.063 | 0.143 |
| Argon | Overlay vs Flat tools | VSTAT pooled (300) | 76.8 | 79.6 | +2.8 | [-2.0, +7.5] | 0.263 | 0.532 |
| Argon | Overlay vs Video plan | VI (144) | 51.4 | 43.1 | -8.3 | [-16.7, +0.0] | 0.072 | 0.073 |
| Argon | Overlay vs Video plan | VI perception (33) | 42.4 | 54.5 | +12.1 | [+0.0, +27.3] | 0.218 | 0.219 |
| Argon | Overlay vs Video plan | YT numeric (100) | 71.5 | 70.0 | -1.5 | [-9.7, +6.3] | 0.736 | 1.000 |
| Argon | Overlay vs Video plan | YT MCQ (100) | 78.0 | 80.0 | +2.0 | [-5.0, +9.0] | 0.791 | 0.791 |
| Argon | Overlay vs Video plan | Self-recorded (100) | 80.9 | 86.4 | +5.5 | [-3.0, +14.0] | 0.230 | 0.383 |
| Argon | Overlay vs Video plan | VSTAT pooled (300) | 76.8 | 78.8 | +2.0 | [-2.6, +6.5] | 0.405 | 0.532 |
