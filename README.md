# k-Nearest Neighbors Classifier: Accuracy and Query Speed From Scratch

## Repository Purpose

This repository contains a from-scratch implementation of a k-Nearest Neighbors (kNN) classifier in Python, trained and evaluated on a synthetic 3-class 2D dataset.

The experiment records:

- accuracy at multiple values of k
- a decision boundary visualization at a fixed k
- query time and queries-per-second as dataset size scales
- raw dataset used for training and testing

## Experiment Setup

### Model

kNN is a non-parametric classifier. It does not learn weights or a fixed function. Instead, for a query point, it:

1. computes the distance from the query to every stored training point
2. selects the k nearest training points
3. assigns the query the majority class label among those k neighbors

No training phase exists beyond storing the data. All computational cost occurs at prediction time.

### Dataset

The dataset is generated from the following parameters:

| Parameter | Value |
|---|---|
| Classes | 3 |
| Samples per Class | 300 |
| Total Samples | 900 |
| Class Centers | (0.0, 0.0), (4.0, 4.0), (0.0, 5.0) |
| Class Standard Deviation | 0.9 |
| Test Ratio | 0.2 |
| Random Seed | 42 |

### Distance Metric

Squared Euclidean distance is used for ranking neighbors:

distance = (x1 - x2)^2 + (y1 - y2)^2

The square root is omitted since it does not change the relative ordering of distances, and skipping it avoids an unnecessary computation per comparison.

### Method

For each query point:

- distances to all training points are computed
- indices are sorted by distance
- the k closest labels are selected
- the predicted label is the class with the most votes among those k neighbors, via `numpy.bincount` and `numpy.argmax`

Ties in voting are broken by lowest class index, which is the default behavior of `numpy.argmax`.

## Fixed Hyperparameters

| Parameter | Value |
|---|---|
| k values tested (accuracy) | 1, 3, 5, 10, 25, 50 |
| k used for decision boundary | 5 |
| k used for benchmark | 5 |
| Benchmark dataset sizes | 100, 1,000, 10,000, 100,000 |
| Benchmark queries per size | 100 |

## Outputs

The experiment writes:

- a raw dataset CSV
- an accuracy-vs-k results CSV
- a benchmark results CSV
- an accuracy-vs-k plot
- a decision boundary plot
- a query speed plot

## File Structure

```
knn-from-scratch/
├── main.py
├── results/
│   ├── dataset.csv
│   ├── accuracy.csv
│   ├── benchmark.csv
│   └── plots/
│       ├── accuracy_vs_k.png
│       ├── decision_boundary.png
│       └── benchmark.png
├── README.md
└── requirements.txt
```

## Metrics

### Full Metric Names

| Abbreviation | Full Name |
|---|---|
| k | Number of Nearest Neighbors |
| QPS | Queries Per Second |

### Definitions

| Metric | Definition |
|---|---|
| Accuracy | Fraction of test points assigned the correct label |
| Total Time | Wall-clock time to run all benchmark queries at a given dataset size, in seconds |
| Avg Query Time | Total Time divided by number of benchmark queries, in seconds |
| Queries Per Second | Number of benchmark queries divided by Total Time |

## Results

### Accuracy vs k

| k | Accuracy |
|---|---|
| 1 | 0.97777778 |
| 3 | 0.98333333 |
| 5 | 0.98333333 |
| 10 | 0.98888889 |
| 25 | 0.98888889 |
| 50 | 0.98888889 |

Accuracy rises from k=1 to k=10 and then holds flat through k=50. This is consistent with the class geometry: k=1 is the most sensitive to individual noisy points near class boundaries, while larger k smooths predictions by averaging over a wider neighborhood. Accuracy does not degrade at the tested upper range of k=50, indicating the neighborhood has not yet grown large enough to pull in points from unrelated clusters.

### Query Speed Benchmark

| Dataset Size | Total Time (s) | Avg Query Time (s) | Queries Per Second |
|---|---|---|---|
| 100 | 0.00204640 | 0.00002046 | 48866.30186519 |
| 1,000 | 0.00948730 | 0.00009487 | 10540.40665111 |
| 10,000 | 0.08484350 | 0.00084844 | 1178.64067370 |
| 100,000 | 0.90698050 | 0.00906980 | 110.25595368 |

Queries per second falls as dataset size grows, roughly by an order of magnitude each time dataset size increases by 10x. This reflects the brute-force nature of the implementation: every query computes its distance to every stored training point, so prediction cost scales linearly with dataset size (O(n) per query). There is no training phase to amortize this cost against, unlike parametric models such as linear regression.

## Numerical Comparison Summary

| Metric | Value |
|---|---|
| Best Accuracy | 0.98888889 |
| Best Accuracy k | 10 |
| Worst Accuracy | 0.97777778 |
| Worst Accuracy k | 1 |
| Fastest QPS | 48866.30186519 |
| Fastest QPS Dataset Size | 100 |
| Slowest QPS | 110.25595368 |
| Slowest QPS Dataset Size | 100,000 |
| QPS Drop (100 to 100,000) | 48756.04591151 |

## Decision Boundary

The decision boundary plot is generated at k=5 over a dense grid spanning the padded range of the training data. Each grid point is classified independently using the same `predict` function used for test evaluation, so the plot reflects the same decision rule used to compute accuracy, not an approximation.

Three roughly triangular regions emerge, corresponding to the three class centers. The boundary between the two closer clusters, centered at (4.0, 4.0) and (0.0, 5.0), is visibly less smooth than the boundary separating either of those from the more distant cluster at (0.0, 0.0), consistent with those two classes having a shorter distance between centers relative to their spread.

## Reproducibility Notes

- The dataset is generated with a fixed random seed.
- Class centers, class spread, and samples per class are fixed constants.
- The train/test split is performed after a single seeded shuffle of the combined dataset.
- The benchmark datasets at each size are generated independently of the training dataset, using the same seeded random generator in sequence.
- The same `predict` and `batch_pred` functions are used for accuracy evaluation, the decision boundary grid, and the benchmark, so all three experiments measure the same underlying algorithm.

## Notes on Results

- Accuracy improves monotonically from k=1 through k=10 and then plateaus through k=50.
- Queries per second decreases monotonically as dataset size increases.
- No training cost is incurred at any dataset size; all measured cost is prediction cost.
- The benchmark and the decision boundary both use k=5, isolating dataset size and query volume as the only variables under test in the benchmark.

## Reproduce

1. Set the constants block in `main.py` (seed, class centers, class standard deviation, samples per class, k values, benchmark sizes).
2. Run `main.py`.
3. Dataset, accuracy results, and benchmark results are written to `results/`.
4. Plots are written to `results/plots/`.

-Mallikarjun Shankar