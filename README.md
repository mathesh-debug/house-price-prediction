# House Price Prediction System

Predicts house sale prices from property features using Linear Regression, with a Streamlit web app.

## Steps
- Cleans and explores the Ames Housing data
- Removes unusually large houses and fills missing values
- Trains a Linear Regression model on the log of the price
- Finds the most important features
- Saves the model and loads it in a Streamlit app

## Results (test data)
| Metric | Score |
|---|---|
| R2 | 0.917 |
| Mean absolute error | $16,469 |
| Root mean squared error | $24,282 |

Always guessing the median price gives a mean absolute error of $58,197.

## Run the app
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files
- `house_price_prediction.ipynb`: data analysis and model training
- `app.py`: Streamlit app
- `house_model.pkl`: saved model
- `requirements.txt`: libraries needed

## Limitation
The data covers Ames, Iowa (USA) from 2006 to 2010, so the estimates do not apply to other places or current prices.

## Data source
Ames Housing dataset by Dean De Cock, via [wblakecannon/ames](https://github.com/wblakecannon/ames).

## Author
Mathesh M ([GitHub](https://github.com/mathesh-debug))
