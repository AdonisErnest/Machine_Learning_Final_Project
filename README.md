# Predicting Used Car Prices

**CPTR 435 – Machine Learning, Final Project (Fall 2026)**
**Team:** Adonis Ernest, Pablo Cisneros, David May

A regression project that predicts the listed price of a used car from its brand, age,
mileage, engine, transmission, fuel type, and accident history. We compare a random forest
baseline with a Keras neural network, using mean absolute error (MAE) in dollars as the
primary metric.

## Results

Both models were tuned on the validation set only; the test set was used once at the end.
The random forest was selected because it had the lower validation MAE.

| Model | Validation MAE (USD) | Test MAE (USD) | Validation RMSE (USD) | Test RMSE (USD) |
|---|---|---|---|---|
| **Random forest** (selected) | 8,564 | 11,968 | 17,244 | 67,667 |
| Neural network (20% dropout) | 9,294 | 11,687 | 18,536 | 61,419 |

Lower is better. Most of the test error comes from a few rare exotic cars
(e.g., a 2005 Porsche Carrera GT listed at 1.6 million USD); for typical cars the model's
errors are about 12–13% of the price.

## Repository structure

    data/
      used_cars.csv          original dataset
      train.csv, val.csv,    70 / 15 / 15 split (stratified by mileage, seed 42)
      test.csv
      preprocessor.joblib    fitted preprocessing pipeline (fit on training data only)
    notebooks/
      Final_Project.ipynb    ← the submitted notebook (Sections 1–6)
      01_data_prep.ipynb     working notebook: data, split, preprocessing (Adonis)
      02_baseline_model.ipynb  working notebook: random forest (David)
      03_neural_network.ipynb  working notebook: neural network (Pablo)

## How to run

1. Install Python 3.10+ and the packages:
   `pip install pandas numpy scikit-learn matplotlib tensorflow joblib`
2. Open `notebooks/Final_Project.ipynb` in Jupyter (run it from the `notebooks/` folder so
   the `../data/` paths work).
3. Choose **Kernel → Restart & Run All**. The random forest's results reproduce exactly;
   the neural network's can vary slightly between machines.

## Data and references

- Dataset: Taeef Najib, [Used Car Price Prediction Dataset](https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset), Kaggle (CC BY 4.0).
- Workflow adapted from Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn,
  Keras, and TensorFlow* (Ch. 2), via the CPTR 435 class notebooks.
