from pathlib import Path

import numpy as np
from tensorflow.keras.datasets import imdb
from tensorflow.keras.layers import Dense, Embedding, SimpleRNN
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences


VOCAB_SIZE = 5000
MAX_LENGTH = 100
TRAIN_SAMPLES = 10000
TEST_SAMPLES = 3000
EPOCHS = 3

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "sentiment_rnn_model.keras"


def main():
    """Entrena una RNN simple para clasificar reseñas de IMDB."""
    np.random.seed(42)

    print("Cargando dataset IMDB desde Keras...")
    (x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=VOCAB_SIZE)

    # Reducimos el dataset para que el entrenamiento sea ligero en CPU.
    x_train = x_train[:TRAIN_SAMPLES]
    y_train = y_train[:TRAIN_SAMPLES]
    x_test = x_test[:TEST_SAMPLES]
    y_test = y_test[:TEST_SAMPLES]

    print("Aplicando padding a las reseñas...")
    x_train = pad_sequences(x_train, maxlen=MAX_LENGTH)
    x_test = pad_sequences(x_test, maxlen=MAX_LENGTH)

    print("Creando modelo SimpleRNN...")
    model = Sequential(
        [
            Embedding(input_dim=VOCAB_SIZE, output_dim=32),
            SimpleRNN(32),
            Dense(1, activation="sigmoid"),
        ]
    )

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    print("Entrenando modelo...")
    model.fit(
        x_train,
        y_train,
        epochs=EPOCHS,
        batch_size=64,
        validation_split=0.2,
    )

    print("Evaluando modelo...")
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Precisión final en prueba: {accuracy * 100:.2f}%")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    print(f"Modelo guardado en: {MODEL_PATH}")


if __name__ == "__main__":
    main()
