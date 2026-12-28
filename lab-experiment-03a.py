import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier

# Sample Fruits Dataset: [Weight, Sweetness, Label]
# Label: 0 = Apple, 1 = Orange, 2 = Banana
data = np.array([
    [150, 7, 0], # Apple
    [160, 8, 0], # Apple
    [170, 7, 0], # Apple
    [130, 6, 1], # Orange
    [140, 5, 1], # Orange
    [135, 6, 1], # Orange
    [180, 9, 2], # Banana
    [190, 10, 2], # Banana
    [200, 10, 2] # Banana
])

# Features (Weight, Sweetness) and Labels (Fruit Type)
X = data[:, :-1] # Features: Weight and Sweetness
Y = data[:, -1] # Labels: 0 = Apple, 1 = Orange, 2 = Banana

# Query Point: New fruit to classify
query_point = np.array([[165, 8]]) # Weight: 165g, Sweetness: 8
k = 3 # Number of nearest neighbors

# Initialize KNN classifier with different distance metrics
metrics = ["euclidean", "manhattan", "cosine"]
fruit_classes = {0: "Apple", 1: "Orange", 2: "Banana"} # Mapping of labels to fruit names

for metric in metrics:
    knn = KNeighborsClassifier(n_neighbors=k, metric=metric)
    knn.fit(X, Y)
    distances, neighbors = knn.kneighbors(query_point)

    # Display the top-k nearest neighbors with distances and their class labels
    top_k_neighbors = sorted(zip(distances[0], neighbors[0]), key=lambda x: x[0])
    top_k_with_labels = [(dist, idx, fruit_classes[Y[idx]]) for dist, idx in top_k_neighbors]
    print(f"Top-k Neighbors: {top_k_with_labels}")

    # Predict the class of the query point
    prediction = knn.predict(query_point)[0]
    print(f"Prediction: {fruit_classes[prediction]} (Class {prediction})\n")

    # Plot the dataset and query point
    plt.figure(figsize=(8, 6))
    colors = ['r', 'g', 'b'] # Red = Apple, Green = Orange, Blue = Banana
    labels = ['Apple', 'Orange', 'Banana']

    for i in range(3): # We have 3 classes
        class_data = X[Y == i]
        plt.scatter(class_data[:, 0], class_data[:, 1], color=colors[i], label=labels[i])

    # Plot the query point (black star)
    plt.scatter(query_point[0, 0], query_point[0, 1], color='black', marker='*', s=200, label='Query Point')

    # Highlight the top k nearest neighbors
    for _, idx, label in top_k_with_labels:
        plt.scatter(X[idx, 0], X[idx, 1], color='yellow', edgecolors='black', s=100, label=f'Top-k Neighbor ({label})')

    plt.scatter(query_point[0, 0], query_point[0, 1], color=colors[prediction],
                marker='*', s=200, label=f'Predicted: {labels[prediction]}')

    plt.title(f"KNN Classification with {metric.capitalize()} Distance")
    plt.xlabel("Weight (g)")
    plt.ylabel("Sweetness")
    plt.legend()
    plt.grid(True)
    plt.show()
