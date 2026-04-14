import numpy as np
from sklearn.linear_model import LinearRegression

# Study hours vs marks
X = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)
y = np.array([35, 40, 50, 60, 70])

model = LinearRegression()
model.fit(X, y)

# Predict marks for 6 hours study
prediction = model.predict([[6]])
print("Predicted Marks:", prediction[0])
