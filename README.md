# sentiment-rnn

## Objetivo

Crear un clasificador sencillo de comentarios positivos y negativos usando una red neuronal recurrente simple en Python con TensorFlow/Keras.

El modelo clasifica reseñas de películas en dos clases:

- Positivo
- Negativo

## Qué es una RNN

Una RNN, o red neuronal recurrente, es un tipo de red neuronal diseñada para trabajar con datos secuenciales. A diferencia de una red neuronal tradicional, una RNN procesa la información paso a paso y mantiene una memoria interna simple de los elementos anteriores de la secuencia.

En este proyecto, cada reseña se interpreta como una secuencia de palabras. La RNN lee esas palabras en orden y aprende patrones que ayudan a decidir si el comentario expresa una opinión positiva o negativa.

## Explicación académica

Este proyecto utiliza una red neuronal recurrente simple para clasificar comentarios como positivos o negativos. Se utiliza una RNN porque el texto es una secuencia de palabras, y el orden de esas palabras puede influir en el significado del comentario. El modelo aprende patrones dentro de las reseñas de películas para identificar si una opinión expresa un sentimiento favorable o desfavorable.

El dataset utilizado es IMDB, incluido en Keras, el cual contiene reseñas de películas etiquetadas como positivas o negativas. Para facilitar el entrenamiento, se usan únicamente las palabras más frecuentes y se limita la longitud de cada reseña.

## Dataset utilizado

Se usa el dataset IMDB incluido en Keras:

```python
from tensorflow.keras.datasets import imdb
```

Este dataset contiene reseñas de películas etiquetadas como positivas o negativas. Para mantener el entrenamiento ligero, el proyecto usa solo las 5000 palabras más frecuentes, reseñas con longitud máxima de 100 palabras, 10000 ejemplos de entrenamiento y 3000 ejemplos de prueba.

## Problema que resuelve

El sistema permite analizar un comentario de texto y estimar si su sentimiento es positivo o negativo. Esto es útil como introducción al procesamiento de lenguaje natural y a la clasificación binaria con redes neuronales.

## Estructura del proyecto

```text
sentiment-rnn/
├── models/
│   └── sentiment_rnn_model.keras
├── src/
│   ├── train_model.py
│   └── predict.py
├── app.py
├── requirements.txt
└── README.md
```

El archivo `models/sentiment_rnn_model.keras` se genera después de entrenar el modelo.

## Instalación

Desde la carpeta `sentiment-rnn`, crea un entorno virtual e instala las dependencias:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

En Windows, la activación del entorno virtual puede hacerse con:

```bash
venv\Scripts\activate
```

## Entrenamiento del modelo

Antes de usar la aplicación, entrena el modelo:

```bash
python src/train_model.py
```

El script carga el dataset IMDB desde Keras, aplica padding, entrena una red con `Embedding`, `SimpleRNN` y `Dense`, evalúa el modelo y lo guarda en:

```text
models/sentiment_rnn_model.keras
```

## Ejecución de la aplicación

Después de entrenar el modelo, ejecuta la interfaz con Streamlit:

```bash
streamlit run app.py
```

## Ejemplo de uso

Comentario:

```text
this movie was very good and exciting
```

Resultado esperado:

```text
Resultado: Positivo
Confianza: 87.45%
```

El porcentaje exacto puede variar según el entrenamiento.

## Limitaciones del modelo

- Usa una `SimpleRNN`, por lo que no captura dependencias largas tan bien como modelos LSTM, GRU o Transformers.
- El vocabulario está limitado a las 5000 palabras más frecuentes del dataset IMDB.
- Cada reseña se recorta o rellena a 100 palabras.
- El entrenamiento usa una parte reducida del dataset para que pueda ejecutarse en una computadora normal sin GPU.
- El modelo está entrenado principalmente con reseñas de películas en inglés, por lo que no está optimizado para otros idiomas o dominios.
