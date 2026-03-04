import numpy as np
from tensorflow import keras

# Build a Conv-LSTM model using keras — conv layers first, then LSTM
def build_conv_lstm_model(input_length=960, num_classes=3):
    model = keras.Sequential([
        # conv layers to extract local patterns from the signal
        keras.layers.Conv1D(32, kernel_size=7, padding='same', activation='relu', input_shape=(input_length, 3)),
        keras.layers.MaxPooling1D(pool_size=4),   # 960 -> 240

        keras.layers.Conv1D(64, kernel_size=5, padding='same', activation='relu'),
        keras.layers.MaxPooling1D(pool_size=4),   # 240 -> 60

        # LSTM to capture patterns over time
        keras.layers.LSTM(128),

        keras.layers.Dropout(0.4),
        keras.layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model
