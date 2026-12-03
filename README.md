# MNIST Handwritten Digit Classification

A beginner-friendly traditional machine-learning project using the Keras MNIST dataset, a Scikit-learn `SGDClassifier`, and a Streamlit upload app.

## Files

- `MNIST_Classification.ipynb` — guided exploration, preprocessing, training, metrics, confusion matrix, error inspection, iteration experiment, optional Logistic Regression, and model save/reload.
- `preprocessing.py` — single shared preprocessing implementation used by notebook and app.
- `app.py` — upload and prediction interface.
- `requirements.txt` — Python dependencies.

## Run locally

Use Python 3.10 or 3.11 in a virtual environment. From this folder:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements-notebook.txt
jupyter notebook MNIST_Classification.ipynb
```

Run notebook cells in order. The first call to Keras `mnist.load_data()` downloads MNIST and needs an internet connection. The notebook writes `mnist_digit_classifier.pkl` in the working directory. Keep that file beside `app.py` and `preprocessing.py` if you want the app to use your saved model.

Then start the app:

```bash
streamlit run app.py
```

Upload one clear digit on a plain background. The app shows the uploaded image and the 28 × 28 model input. The helper converts to grayscale, estimates background polarity from the border, inverts likely light-page images, resizes, scales to 0–1, and flattens to 784 features. Inspect the preview; this simple polarity check can be uncertain on busy or cropped images.

## Deploy on Streamlit Community Cloud

1. Sign in to Streamlit Community Cloud, choose **Create app**, and connect this repository.
2. Select the branch and set the main file path to `app.py`.
3. Deploy and wait for the build to finish. On the first image upload, the app downloads and checksum-verifies the official Keras MNIST archive, trains the same `SGDClassifier`, and caches it for the running app. This first prediction needs internet access and can take longer. If `mnist_digit_classifier.pkl` is present beside `app.py`, the app loads that file instead.
4. Open the app URL and test a clear digit image.

A Streamlit account and repository access are needed to publish the URL.

## Important

The notebook intentionally contains code and explanations but no fabricated execution results. Run it to generate genuine outputs and metrics on your machine. Test-set accuracy can vary with software versions and classifier settings.
