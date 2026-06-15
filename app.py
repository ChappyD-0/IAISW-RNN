import streamlit as st

from src.predict import predict_sentiment


st.set_page_config(
    page_title="Clasificador RNN de sentimientos",
)

st.title("Clasificador de comentarios positivos y negativos con RNN")

st.write(
    "Este proyecto usa una red neuronal recurrente simple entrenada con el "
    "dataset IMDB de Keras para clasificar reseñas de películas como positivas "
    "o negativas."
)

comment = st.text_area(
    "Comentario",
    placeholder="this movie was very good and exciting",
)

if st.button("Analizar comentario"):
    try:
        sentiment, confidence = predict_sentiment(comment)
        st.write(f"Comentario: {comment}")
        st.success(f"Resultado: {sentiment}")
        st.info(f"Confianza: {confidence:.2f}%")
    except FileNotFoundError as error:
        st.error(str(error))
        st.code("python src/train_model.py\nstreamlit run app.py", language="bash")
    except ValueError as error:
        st.warning(str(error))
