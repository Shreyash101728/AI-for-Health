import numpy as np
from tensorflow import keras

# Build a simple 1D CNN model using keras — no class needed
def build_cnn_model(input_length=960, num_classes=3):
    model = keras.Sequential([
        # 1st conv block
        keras.layers.Conv1D(16, kernel_size=7, padding='same', activation='relu', input_shape=(input_length, 3)),
        keras.layers.MaxPooling1D(pool_size=2),

        # 2nd conv block
        keras.layers.Conv1D(32, kernel_size=5, padding='same', activation='relu'),
        keras.layers.MaxPooling1D(pool_size=2),

        # 3rd conv block
        keras.layers.Conv1D(64, kernel_size=5, padding='same', activation='relu'),
        keras.layers.MaxPooling1D(pool_size=2),

        # flatten and classify
        keras.layers.Flatten(),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model
