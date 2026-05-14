import tensorflow as tf

model = tf.keras.models.load_model('mobilenet_rock.h5')

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.inference_input_type = tf.float32

tflite_model = converter.convert()


with open('model.tflite', 'wb') as f:
    f.write(tflite_model)