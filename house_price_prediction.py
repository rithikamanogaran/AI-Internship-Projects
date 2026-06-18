from sklearn.linear_model import LinearRegression
import numpy as np

X = np.array([[1000], [1500], [2000], [2500], [3000]])

y = np.array([
    200000,
    300000,
    400000,
    500000,
    600000
])

model = LinearRegression()

model.fit(X, y)

new_house = np.array([[1800]])

prediction = model.predict(new_house)

print("HOUSE PRICE PREDICTION")
print("Predicted Price:", prediction[0])