import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from tensorflow.keras.datasets import imdb
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


VOCAB_SIZE = 5000
MAX_LENGTH = 100
START_INDEX = 1
OOV_INDEX = 2
INDEX_FROM = 3

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "sentiment_rnn_model.keras"


@lru_cache(maxsize=1)
def _get_model():
    """Carga el modelo una sola vez durante la ejecución."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "El modelo no ha sido entrenado todavía. Primero ejecuta: "
            "python src/train_model.py"
        )

    return load_model(MODEL_PATH)


@lru_cache(maxsize=1)
def _get_word_index():
    """Obtiene el índice de palabras usado por el dataset IMDB de Keras."""
    return imdb.get_word_index()


def _text_to_sequence(text):
    """Convierte texto libre en una secuencia numérica compatible con IMDB."""
    word_index = _get_word_index()
    words = re.findall(r"[a-zA-Z']+", text.lower())

    sequence = [START_INDEX]
    for word in words:
        index = word_index.get(word)

        if index is None:
            sequence.append(OOV_INDEX)
            continue

        imdb_index = index + INDEX_FROM
        sequence.append(imdb_index if imdb_index < VOCAB_SIZE else OOV_INDEX)

    return sequence


def predict_sentiment(text):
    """
    Predice si un comentario es positivo o negativo.

    Returns:
        tuple[str, float]: Sentimiento y porcentaje de confianza.
    """
    if not text or not text.strip():
        raise ValueError("Ingresa un comentario antes de analizarlo.")

    model = _get_model()
    sequence = _text_to_sequence(text)
    padded_sequence = pad_sequences([sequence], maxlen=MAX_LENGTH)

    prediction = float(model.predict(padded_sequence, verbose=0)[0][0])

    if prediction >= 0.5:
        sentiment = "Positivo"
        confidence = prediction * 100
    else:
        sentiment = "Negativo"
        confidence = (1 - prediction) * 100

    return sentiment, confidence


if __name__ == "__main__":
    user_text = input("Comentario: ")
    result, confidence = predict_sentiment(user_text)
    print(f"Resultado: {result}")
    print(f"Confianza: {confidence:.2f}%")
