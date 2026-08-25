# USA Housing Price Prediction

This is a regression project where I tried to predict house prices using a few basic features like area income, house age, number of rooms and population. Dataset is the USA_Housing dataset from Kaggle (5000 rows).

## Live App

I built a simple web app using Streamlit where you can enter house details and get an instant price estimate.

Live demo: https://house-price-prediction-zxew225ksc6zdhrynjzyiw.streamlit.app/

## What I did

I cleaned the data first and checked for missing values. Dropped the Address column since it was just text and not useful for prediction. Then I scaled the features and split the data into training and testing sets.

After that I trained 4 different regression models to see which one gives the best results:

- Linear Regression
- Decision Tree
- Random Forest
- Gradient Boosting

## Results

| Model | RMSE |
|---|---|
| Linear Regression | ~$100,500 |
| Gradient Boosting | ~$111,300 |
| Random Forest | ~$122,400 |
| Decision Tree | ~$177,100 |

Average house price in this dataset is around $1.2 million. So the best model (Linear Regression) is off by about 8% on average. Not bad for a first attempt.

## Why Linear Regression won

I expected the more complex models like Random Forest to do better but that didn't happen here. Turns out this dataset has a pretty linear relationship between the features and price, so a simple model fits it well. The complex models didn't really add anything extra in this case.

## Live App

I also built a simple web app using Streamlit where you can enter house details and get an instant price estimate.

Live demo: [add your Streamlit link here]

## Tools I used

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Streamlit

## Files in this repo

- `USA_Housing_Portfolio_FINAL.ipynb` — the full notebook with all the analysis and model training
- `app.py` — the Streamlit app
- `USA_Housing.csv` — the dataset
- `requirements.txt` — libraries needed to run the app

## How to run it yourself

1. Download or clone this repo
2. Install the requirements: `pip install -r requirements.txt`
3. Run the app: `streamlit run app.py`

## Things I'd try next

Tuning the hyperparameters on Random Forest and Gradient Boosting to see if they can catch up. Also want to try cross-validation instead of just one train/test split to get a more solid score.
