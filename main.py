import numpy as np
import csv 
import matplotlib.pyplot as plt
import os
import time

RANDOM_SEED = 42
N_CLASSES = 3
SAMPLES_PER_CLASS = 300
CLASS_CENTERS = [(0.0, 0.0), (4.0, 4.0), (0.0, 5.0)]
CLASS_STD = 0.9
TEST_RATIO = 0.2
DATASET_PATH = "results/dataset.csv"
K_VALUES = [1, 3, 5, 10, 25, 50]
BOUNDARY_K = 5
BENCHMARK_K = 5
BENCHMARK_SIZES = [100, 1000, 10000, 100000]
BENCHMARK_QUERIES = 100

def generate_cluster(center, std, n_samples, label, rng):
    points = rng.normal(loc=center, scale=std, size=(n_samples, 2))
    labels = np.full(n_samples, label, dtype=int)
    return points, labels

def compute_distances(train_points, query):
    diff = train_points - query
    return np.sum(diff ** 2, axis = 1)

def predict(train_points, train_labels, query, k):
    distances = compute_distances(train_points, query)
    nearest_indices = np.argsort(distances)[:k]
    nearest_labels = train_labels[nearest_indices]
    votes = np.bincount(nearest_labels)
    return np.argmax(votes)

def batch_pred(train_points, train_labels, queries, k):
    predictions = []
    for query in queries:
        pred = predict(train_points, train_labels, query, k)
        predictions.append(pred)
    return np.array(predictions)

rng = np.random.default_rng(RANDOM_SEED)

points = []
labels = []

for label, center in enumerate(CLASS_CENTERS):
    cluster_points, cluster_labels = generate_cluster(center, CLASS_STD, SAMPLES_PER_CLASS, label, rng)

    points.append(cluster_points)
    labels.append(cluster_labels)

points = np.vstack(points)
labels = np.concatenate(labels)

indices = rng.permutation(len(points))

points = points[indices]
labels = labels[indices]

split = int((1 - TEST_RATIO) * len(points))

train_points = points[:split]
train_labels = labels[:split]

test_points = points[split:]    
test_labels = labels[split:]

print(f"Training samples: {len(train_points)}")
print(f"Test samples: {len(test_points)}")

os.makedirs("results", exist_ok=True)
os.makedirs("results/plots", exist_ok=True)

with open(DATASET_PATH, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["x", "y", "label"])
    for (x, y), label in zip(points, labels):
        writer.writerow([x, y, label])

results = []

print("Accuracy vs k")
print("-" * 25)

for k in K_VALUES:
    predictions = batch_pred(train_points, train_labels, test_points, k)
    accuracy = np.mean(predictions == test_labels)
    results.append((k, accuracy))
    print(f"k={k:<2}, Accuracy={accuracy:.4f}")

with open("results/accuracy.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["k", "accuracy"])
    writer.writerows(results)

k_values = [row[0] for row in results]
accuracies = [row[1] for row in results]

plt.figure(figsize=(8, 5))
plt.plot(k_values, accuracies, marker="o")
plt.xlabel("k")
plt.ylabel("Accuracy")
plt.title("Accuracy vs k")
plt.grid(True)

plt.savefig("results/plots/accuracy_vs_k.png")
plt.close()

padding = 1.0

x_min = points[:, 0].min() - padding
x_max = points[:, 0].max() + padding
y_min = points[:, 1].min() - padding
y_max = points[:, 1].max() + padding

resolution = 0.05

xx, yy = np.meshgrid(np.arange(x_min, x_max, resolution), np.arange(y_min, y_max, resolution))
grid_points = np.c_[xx.ravel(), yy.ravel()]
grid_predictions = batch_pred(train_points, train_labels, grid_points, BOUNDARY_K)

grid_predictions = grid_predictions.reshape(xx.shape)

plt.figure(figsize=(8, 8))
plt.contourf(xx, yy, grid_predictions, alpha=0.4, cmap="viridis")
plt.scatter(train_points[:, 0], train_points[:, 1], c=train_labels, edgecolors="black", s=25, cmap="viridis")
plt.title(f"kNN Decision Boundary (k={BOUNDARY_K})")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.savefig("results/plots/decision_boundary.png", dpi=300)

plt.close()

benchmark_results = []

print("Query Speed Benchmark")
print("-" * 25)

for size in BENCHMARK_SIZES:

    benchmark_points = rng.normal(loc=0, scale=1, size=(size, 2))
    benchmark_labels = rng.integers(0, N_CLASSES, size=size)
    benchmark_queries = rng.normal(loc=0, scale=1, size=(BENCHMARK_QUERIES, 2))

    start = time.perf_counter()
    batch_pred(benchmark_points, benchmark_labels, benchmark_queries, BENCHMARK_K)
    elapsed = time.perf_counter() - start

    average_query_time = elapsed / BENCHMARK_QUERIES
    queries_per_second = BENCHMARK_QUERIES / elapsed

    benchmark_results.append([size, elapsed, average_query_time, queries_per_second])

    print(f"{size:>6} samples | " f"{average_query_time:.8f} s/query | " f"{queries_per_second:.2f} queries/s")

with open("results/benchmark.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["dataset_size", "total_time_s", "avg_query_time_s", "queries_per_second"])
    writer.writerows(benchmark_results)

sizes = [row[0] for row in benchmark_results]
qps = [row[3] for row in benchmark_results]

plt.figure(figsize=(8, 5))
plt.plot(sizes, qps, marker="o")
plt.xscale("log")
plt.xlabel("Dataset size (log scale)")
plt.ylabel("Queries per second")
plt.title(f"kNN Query Speed vs Dataset Size (k={BENCHMARK_K})")
plt.grid(True)

plt.savefig("results/plots/benchmark.png")
plt.close()