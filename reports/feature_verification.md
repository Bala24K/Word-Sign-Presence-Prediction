# Feature verification (holistic_v1)

| Split | Kind | IDs in CSV | Valid feature file | Missing | Invalid/corrupt |
|---|---|---|---|---|---|
| train | query | 1410 | 1410 | 0 | 0 |
| train | sentence | 7857 | 7857 | 0 | 0 |
| val | query | 576 | 576 | 0 | 0 |
| val | sentence | 1258 | 1258 | 0 | 0 |
| test | query | 555 | 555 | 0 | 0 |
| test | sentence | 1266 | 1266 | 0 | 0 |

## Per-kind statistics

```json
{
  "query": {
    "files": 1419,
    "T_min/med/max": [
      25,
      57,
      267
    ],
    "featurized_T_min/med/max": [
      7,
      34,
      242
    ],
    "feature_dims": {
      "100": 1419
    },
    "stored_fps": {
      "15.0": 1419
    },
    "pose_detect_rate_mean": 0.9934040488402539,
    "lh_rate_mean": 0.32086713073982615,
    "rh_rate_mean": 0.46091638155495523,
    "videos_no_hands_at_all": 2,
    "videos_with_nonfinite_features": 0
  },
  "sentence": {
    "files": 7910,
    "T_min/med/max": [
      31,
      73,
      387
    ],
    "featurized_T_min/med/max": [
      31,
      73,
      387
    ],
    "feature_dims": {
      "100": 7910
    },
    "stored_fps": {
      "15.0": 7910
    },
    "pose_detect_rate_mean": 0.999911425605223,
    "lh_rate_mean": 0.9331145195407521,
    "rh_rate_mean": 0.9201961074135019,
    "videos_no_hands_at_all": 0,
    "videos_with_nonfinite_features": 0
  }
}
```

## Extraction failures in manifest: 0
