import tensorflow as tf

print("TensorFlow версия:", tf.__version__)
print("CUDA доступен:", tf.test.is_built_with_cuda())
