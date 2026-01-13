# src/predict_utils.py
import numpy as np
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image

IMG_SIZE = 128

def preprocess_image(image, target_size=(IMG_SIZE, IMG_SIZE)):
    """
    Accepts a PIL Image (or any file-like opened with PIL)
    Returns: numpy array shaped (1, H, W, 3), scaled [0,1]
    """
    if image.mode != 'RGB':
        image = image.convert('RGB')
    image = image.resize(target_size)
    arr = img_to_array(image) / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr
