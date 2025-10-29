# Iris Flower Classification

Interactive Flask app that classifies Iris species and now explains its reasoning with confidence scores and a PCA visualization of the training data. It is still a compact project, but the updated workflow shows more of how the model thinks instead of just returning a label.

## What Changed

- `trainer.py` now trains a `Pipeline` with scaling + `SVC(probability=True)` and exports a single `model.pkl` artifact that includes the fitted model, PCA transformer, and 2D projections of the training set.
- The `/predict` route reports per-class probabilities, a short rationale comparing the top classes, and coordinates for plotting the submitted sample against the historical data.
- `predictPage.html` renders a Plotly scatter chart and a confidence table, then automatically returns to the landing page after 20 seconds.

## Requirements

Install the core dependencies (add them to your environment/requirements as you prefer):

```
pip install flask numpy pandas scikit-learn joblib matplotlib
```

Plotly is loaded from a CDN inside the template, so no extra installation is required for the visualization.

## Getting Started

1. **Train (or retrain) the model**  
   ```
   python trainer.py
   ```  
   This downloads the Iris dataset, evaluates several baseline algorithms, fits the final probability-enabled SVC pipeline, performs a PCA fit, and writes `model.pkl`. If you change any training code, rerun this step before restarting the API. The API will raise a clear error if it detects an older `model.pkl` format.

2. **Run the API**  
   ```
   python api.py
   ```  
   Flask serves on `http://localhost:8000` with debug mode enabled. Navigate there to open the form and submit measurements.

3. **Explore the prediction page**  
   After submitting a sample, the prediction view shows:
   - The most likely species with natural-language rationale.
   - A probability table for each class (with inline bars for quick scanning).
   - A Plotly scatter plot that overlays your sample (star marker) on the PCA projection of the training data.  
   The page auto-redirects back to the home form after 20 seconds so you can try another combination quickly.

## Screenshots

- **index.html**

  ![index.html](index.JPG)

- **predictPage.html**

  ![predictPage.html](predictPage.JPG)

## How It Flows

1. `index.html` gathers the four flower measurements and posts them to `/predict`.
2. `api.py` loads `model.pkl`, validates the inputs, obtains the predicted class and probability distribution, projects the sample with PCA, and renders `predictPage.html` with the enriched context.
3. The template visualizes the response and issues an automatic refresh back to `/` to keep the interaction loop tight.
