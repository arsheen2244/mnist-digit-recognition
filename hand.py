import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt
import random
import matplotlib.pyplot as plt

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = x_train / 255.0
x_test = x_test / 255.0
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
model.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test))
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"Test Accuracy: {test_acc * 100:.2f}%")
predictions = model.predict(x_test)
# ...existing code...

num_samples = 10  # Number of random handwritten images to test

for _ in range(num_samples):
    index = random.randint(0, len(x_test)-1)
    sample = x_test[index].reshape(1,28,28,1)
    prediction = model.predict(sample)
    predicted_digit = np.argmax(prediction)
    
    plt.imshow(x_test[index].reshape(28,28), cmap='gray')
    plt.title(f"Predicted: {predicted_digit}, True Label: {y_test[index]}")
    plt.axis('off')
    plt.show()

# Visualize first test image and prediction
plt.imshow(x_test[0].reshape(28,28), cmap='gray')
plt.title(f"Predicted: {np.argmax(predictions[0])}")
plt.show()

# Visualize first test image and prediction
plt.imshow(x_test[0].reshape(28,28), cmap='gray')
plt.title(f"Predicted: {np.argmax(predictions[0])}")
plt.show()
model.save('mnist_digit_recognition_model.h5')
from tensorflow.keras.models import load_model

model = load_model('mnist_digit_recognition_model.h5')

# Example: Predict a new image
new_prediction = model.predict(x_test[0].reshape(1,28,28,1))
print(f"Predicted Label: {np.argmax(new_prediction)}")

