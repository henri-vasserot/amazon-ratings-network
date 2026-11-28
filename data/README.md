# Data

The study uses the [Amazon ratings edge list](https://networkrepository.com/rec-amazon-ratings.php)
distributed by Network Repository. Obtain the [source ZIP](https://nrvis.com/download/data/dynamic/rec-amazon-ratings.zip)
and extract `rec-amazon-ratings.edges` into `data/raw/`.

SHA-256 for the archive used in the verification run:

```text
92e0faa43546374434ff6d1659d4baa54aaad6e046708dce66feb252cbc9d68d
```

The input is a headerless, comma-separated file with user ID, item ID,
rating and Unix timestamp, in that order. IDs and timestamps are integers,
and ratings are numeric in the range 1–5. Each exact duplicate row is
removed before sampling. Repeated observations of the same user–item pair
are averaged for rating prediction before splitting. The timestamp is
retained for deduplication and unused by the prediction models.

The original dataset stays with its source. `demo/ratings.edges` contains
synthetic interactions generated with Python's random seed 42 for 120
users and four disjoint item pools. One popular item connects all four
groups. The demo is for exercising the analysis. Its results describe
the fixture.
