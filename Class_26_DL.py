# ANN
import tensorflow as tf

print("--- TensorFlow Status ---")
# Check the TensorFlow version
print(f"TensorFlow version: {tf.__version__}")

# Check if Python can see your CPU/GPU devices through TF
devices = tf.config.list_physical_devices()
print(f"Available devices: {devices}")

print("-------------------------")
if tf.__version__:
    print("Success! TensorFlow is up and running successfully.")