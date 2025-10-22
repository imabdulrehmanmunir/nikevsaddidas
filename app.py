import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder

# Define the path to the saved model
model_path = 'cnn_model.h5'

# Load the trained model
try:
    model = tf.keras.models.load_model(model_path)
    st.success("Model loaded successfully!")
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# Define the target image size
target_size = (64, 64)

# Assuming you know the possible classes or can load them from a file
# For this example, let's assume the classes are 'nike' and 'adidas' based on the previous output
# In a real application, you would ideally save and load the LabelEncoder or the class names
# from the training phase.
class_names = ['nike', 'adidas'] # Replace with your actual class names
label_encoder = LabelEncoder()
label_encoder.fit(class_names)


st.title("Image Classification with CNN")

st.write("Upload an image and the model will predict its class.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png", "bmp"])

if uploaded_file is not None:
    try:
        # Load the uploaded image
        image = Image.open(uploaded_file)

        # Display the uploaded image
        st.image(image, caption="Uploaded Image", use_column_width=True)

        # Preprocess the image
        img = image.convert('RGB') # Ensure consistent channels
        img = img.resize(target_size)
        img_array = np.array(img)
        img_array = img_array / 255.0  # Normalize
        img_array = np.expand_dims(img_array, axis=0) # Add batch dimension

        # Make a prediction
        predictions = model.predict(img_array)

        # Get the predicted class index
        predicted_class_index = np.argmax(predictions, axis=1)[0]

        # Convert the predicted index back to the class label
        predicted_label = label_encoder.inverse_transform([predicted_class_index])[0]


        # Display the prediction
        st.success(f"Prediction: {predicted_label}")

    except Exception as e:
        st.error(f"Error processing image: {e}")
