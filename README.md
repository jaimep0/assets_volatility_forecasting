# Stock Volatility Forecasting

I wanted to test whether machine learning models could predict stock volatility better than a simple historical baseline. For this project, I compared XGBoost, CatBoost, and different GARCH configurations using daily market data from 100 stocks.

The goal is to **predict the realized volatility of the next 20 trading sessions**, not to predict stock prices.

## Data and methodology

I downloaded approximately 10 years of daily OHLCV data (December 2016 to November 2026) from Yahoo Finance using `yfinance`. The dataset includes 100 stocks traded in the US and SPY, which I used as a reference for overall market volatility. Not every stock has data for the full period.

I chose **Yang–Zhang volatility** because it uses overnight returns and intraday price information, rather than relying only on closing prices. The target is the Yang–Zhang volatility realized over the following 20 trading sessions. Volatility values in this analysis are daily, not annualized.

For the predictions, I used 14 features, including:
- Historical Yang–Zhang volatility over 5, 10, 20, and 60 sessions
- SPY volatility over the same windows
- Daily returns and momentum
- Trading volume and relative volume

I split the data chronologically into approximately **70% training, 15% validation, and 15% test**. I also removed 20 sessions at the train/validation and validation/test boundaries to avoid overlapping target windows across the splits. The features are assumed to be available after the market closes.

## Models

I compared six approaches:

1. **Baseline:** Use the last 20 sessions' Yang–Zhang volatility as the forecast for the next 20 sessions
2. **XGBoost**
3. **CatBoost**
4. **GARCH(1,1)**
5. **GARCH(1,3)**
6. **GARCH(3,1)**

XGBoost and CatBoost use the validation set for early stopping. GARCH parameters are estimated using data before the validation period.

I selected the final model based on **validation MAE**. XGBoost had the lowest MAE, while GARCH(1,3) had the lowest RMSE. I also evaluated GARCH against close-to-close realized volatility, but kept those results separate because it is a different volatility measure.

## Results

On the held-out test set:

| Metric | Historical baseline | XGBoost |
| --- | ---: | ---: |
| MAE | 0.007362 | **0.006359** |
| RMSE | 0.010671 | **0.009157** |
| MAPE (average across stocks) | 23.55% | **21.50%** |

XGBoost reduced **MAE by 13.62%** and **RMSE by 14.19%** compared with the historical baseline.

I also looked at prediction errors by stock, rather than relying only on the overall averages. The notebook includes model comparisons, volatility charts, and a distribution of normalized MAE across stocks. The normalized MAE shown in that histogram is different from MAPE: it divides each stock's MAE by its average realized volatility.

## Limitations

This is a research and learning project, not a trading strategy. There are some limitations worth considering:

- The stock universe was selected retrospectively, which may introduce survivorship or selection bias.
- The 20-session forecast windows overlap, so neighboring observations are not independent.
- Results may change across different market conditions and when the data is downloaded again.
- GARCH uses close-to-close returns, while the main target uses Yang–Zhang volatility.

## How to run

The analysis is in [Volatility predictions for stocks.ipynb](Volatility%20predictions%20for%20stocks.ipynb).

Install the main dependencies:

```bash
pip install jupyter numpy pandas yfinance matplotlib scikit-learn xgboost catboost arch
```

Then open the notebook in Jupyter and run the cells in order. The notebook downloads the market data when it runs, so the results may differ slightly from the values reported above.

## License

This project is available under the [MIT License](LICENSE).