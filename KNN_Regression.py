import numpy as np
from sklearn.neighbors import KNeighborsRegressor

# Sample Fruits Dataset: [Weight, Sweetness, Label]
# Label: 0 = Apple, 1 = Orange, 2 = Banana
data = np.array([
    [150, 7, 0], # Apple: Weight 150g, Sweetness 7
    [160, 8, 0], # Apple
    [170, 7, 0], # Apple
    [130, 6, 1], # Orange: Weight 130g, Sweetness 6
    [140, 5, 1], # Orange
    [135, 6, 1], # Orange
    [180, 9, 2], # Banana: Weight 180g, Sweetness 9
    [190, 10, 2], # Banana
    [200, 10, 2] # Banana
])

# Features (Weight, Sweetness) and Labels (Fruit Type)
X = data[:, 0].reshape(-1, 1) # Features: Weight (reshaped to be 2D)
y = data[:, 1] # Target: Sweetness values

# Initialize KNN Regressor
k = 3 # Number of nearest neighbors

knn_regressor = KNeighborsRegressor(n_neighbors=k)

# Fit the model on the data
knn_regressor.fit(X, y)

# Predict sweetness for a new fruit with weight 165g
new_fruit_weight = np.array([[165]]) # New fruit with weight 165g
predicted_sweetness = knn_regressor.predict(new_fruit_weight)

print(f"Predicted Sweetness for the new fruit (Weight: 165g): {predicted_sweetness[0]}")
