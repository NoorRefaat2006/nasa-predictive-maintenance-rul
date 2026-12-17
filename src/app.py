
import io

import numpy as np

import streamlit as st

from predict import predict_rul_from_sequence

st.set_page_config(page_title="NASA RUL Predictor")

st.title("NASA C-MAPSS - RUL Prediction")

st.write("Upload one preprocessed sequence with 30 time steps.")

uploaded_file = st.file_uploader("Upload NPY file", type=["npy"])

if uploaded_file is not None:

    try:

        sequence = np.load(

            io.BytesIO(uploaded_file.getvalue()),

            allow_pickle=False

        )

        if sequence.ndim not in (2, 3):

            st.error("Expected a 2D or 3D sequence.")

        elif sequence.shape[-2] != 30:

            st.error("Sequence must contain 30 time steps.")

        elif sequence.ndim == 3 and sequence.shape[0] != 1:

            st.error("Upload one sequence only.")

        elif st.button("Predict RUL"):

            prediction = predict_rul_from_sequence(sequence)

            st.success(

                f"Predicted RUL: {float(prediction[0]):.2f} cycles"

            )

    except Exception as e:

        st.error(str(e))
