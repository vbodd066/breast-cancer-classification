# model.py
# Build and train a neural network model

from tensorflow import keras
from tensorflow.keras.callbacks import EarlyStopping

def build_model(n1, n2, activation):
    model = keras.Sequential([
        keras.Input(shape=(30,)),
        keras.layers.Dense(n1, activation=activation),
        keras.layers.Dense(n2, activation=activation),
        keras.layers.Dense(2, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model

def train_model(model, X_train, y_train):
    es = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    model.fit(
        X_train,
        y_train,
        validation_split=0.1,
        epochs=50,
        callbacks=[es],
        verbose=0
    )

    return model
