import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image,ImageOps

st.title("Digit Recognition Using CNN(Keras)")
st.write("Upload an image of a digit (28x28 grascale)")
model=tf.keras.models.load_model("mnist_cnn.keras")
uploaded_files=st.file_uploader("Choose an image...",type="jpg")
if uploaded_files is not None:
    image=Image.open(uploaded_files).convert('L') #convert to grayscale
    image=ImageOps.invert(image)  #invert to match mnist format
    image=image.resize((28,28))
    img_array=np.array(image).reshape(-1,28,28,1)/255.0
    st.image(image,caption="Upload Image",width=150)

    prediction =model.predict(img_array)
    st.success(f"Predicted Digit: {np.argmax(prediction)}")

