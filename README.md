# tf-project

A personal playground for learning machine learning and TensorFlow.

These notebooks are study exercises: small, self-contained experiments I wrote
while working through ML concepts and the TensorFlow/Keras APIs. They aren't a
library or a finished product. Expect comments explaining the basics, the odd
detour, and code that changes as I learn more.

## Notebooks

### [`iris.ipynb`](iris.ipynb): linear classifier on the Iris dataset

A first look at classification with tabular data.

- Loads the classic Iris dataset (150 flowers, 4 measurements, 3 species) from
  scikit-learn and splits it into training and test sets.
- Builds a multinomial logistic-regression model in Keras. This is the modern
  equivalent of the old `tf.estimator.LinearClassifier`: a `Normalization`
  layer followed by a single `Dense` softmax layer, trained with the FTRL
  optimizer.
- Evaluates it on the test set and prints each prediction with its confidence.
- Uses 5-fold stratified cross-validation for a more reliable accuracy
  estimate (about 96%).
- Exports the trained model as a TensorFlow SavedModel and shows how to serve
  it with TensorFlow Serving.

### [`mnist.ipynb`](mnist.ipynb): CNN for handwritten digits

A first convolutional neural network, on the MNIST dataset of 28×28
grayscale digit images.

- Loads MNIST with TensorFlow Datasets (`tfds`) and builds `tf.data` input
  pipelines that normalise, cache, shuffle, batch and prefetch the data.
- Shows sample images from the training and test sets with matplotlib.
- Defines a small CNN (two Conv2D + MaxPooling blocks, then Dense layers)
  with about 225k parameters.
- Trains it for 5 epochs, reaching about 99% accuracy on the test set.

## Running the notebooks

The environment is managed with [uv](https://docs.astral.sh/uv/) and uses
Python 3.13.

```bash
# Create a virtual environment and install the dependencies
uv venv --python 3.13
uv pip install tensorflow tensorflow-datasets importlib_resources \
               scikit-learn matplotlib jupyterlab

# Start Jupyter
uv run jupyter lab
```

Notes:

- `importlib_resources` is listed explicitly because `tensorflow-datasets`
  needs it on Python 3.9+ but doesn't declare it as a dependency. Without it,
  the first download of a dataset fails.
- Everything runs on CPU. If no GPU is available, TensorFlow prints a
  `failed call to cuInit` message, which is harmless.
- Only the notebooks are tracked. Generated folders (the virtual environment,
  exported models, TensorBoard logs) are ignored, so running the notebooks
  recreates them locally.
