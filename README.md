# Customer Churn Prediction System

Python, SQL, Scikit-learn, Matplotlib, Seaborn

A model that predicts whether a telecom customer is likely to cancel their subscription, based on their account details and usage.

- Developed a machine learning model to predict customer churn using Python and SQL.
- Performed data cleaning, exploratory data analysis (EDA), and feature engineering on customer data.
- Built and evaluated classification models using Scikit-learn.
- Visualized churn patterns and customer behavior using Matplotlib and Seaborn.

I picked this because churn prediction is one of the more common real-world use cases for ML in business (telecom, subscriptions, SaaS), and it's a good way to practice the full pipeline - not just training a model, but cleaning data, digging into it with SQL and pandas first, and actually checking whether the model would be useful before calling it done.

## The data

The column layout here follows the standard telecom churn dataset structure that's used a lot for this kind of project - customerID, tenure, contract type, internet service, monthly/total charges, and a bunch of yes/no service flags (tech support, online security, streaming, etc.), with Churn as the target. I generated the actual data myself with a script instead of using the original file, since I wanted this to be something people can regenerate from scratch on their own machine without needing to download anything - but I built it to follow the same relationships you'd expect to see in real churn data (month-to-month contracts churn a lot more than two-year contracts, fiber customers churn more than DSL, tenure and churn are inversely related, etc). Final churn rate came out to about 28%, which lines up with what's typically reported for this kind of dataset.

7,043 rows, 21 columns before any processing. The script that builds it is data/generate_dataset.py.

## Cleaning

Nothing too crazy here - TotalCharges comes in as a text column and has some blank values for customers with zero tenure (brand new accounts, so there's no total yet), so those get converted to numeric and filled with 0. Checked for duplicate customer IDs too, there weren't any. That's all in src/data_cleaning.py.

## SQL side of things

Before jumping into pandas, I loaded the cleaned CSV into a local SQLite database and ran a set of queries to look at churn from a few different angles - overall churn rate, churn rate broken down by contract type, internet service, payment method, tenure bucket, and whether having tech support makes a difference. That's in sql/eda_queries.sql, and sql/run_sql_analysis.py is what actually loads the data and runs the queries.

Some of what came out of that:

Month-to-month contracts churn at about 37%, one-year contracts at 21%, two-year at 17%. Fiber optic customers churn at almost 39% versus 13% for people with no internet service at all. Customers with less than a year of tenure churn at 34.5%, and that drops to 12% for anyone who's stuck around 4+ years. Electronic check as a payment method also stood out - 32.6% churn versus 23-27% for the other payment methods.

None of that is surprising once you see it, but it's useful to confirm before building anything.

## EDA and feature engineering

src/eda.py generates the visual side of this - churn distribution, tenure histograms split by churn, monthly charges boxplots, churn rate by contract/internet/payment method as bar charts, and a correlation heatmap.

For feature engineering (src/feature_engineering.py), I added a tenure_bucket feature since the SQL results showed churn doesn't drop off in a straight line across tenure, it's much steeper in the first year and then flattens out. Categorical columns got one-hot encoded, numeric columns (tenure, MonthlyCharges, TotalCharges) got scaled, and customerID got dropped since it's just an identifier, not something predictive. Ends up as 45 columns after encoding.

## Models

Trained three different classifiers on an 80/20 split and compared them: Logistic Regression, Random Forest, and Gradient Boosting. All three are in src/train_model.py.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 64.8% | 41.5% | 64.4% | 50.5% | 0.710 |
| Random Forest | 68.7% | 44.8% | 53.2% | 48.7% | 0.709 |
| Gradient Boosting | 72.5% | 51.9% | 20.9% | 29.8% | 0.697 |

Logistic Regression ended up with the best ROC-AUC even though its plain accuracy is the lowest of the three, so that's what got saved as the final model. Gradient Boosting looks the best if you only look at accuracy, but its recall is really low - it's basically playing it safe and predicting "no churn" most of the time, which isn't very useful if the actual goal is catching customers before they leave. That's the main reason I went with ROC-AUC as the deciding metric instead of accuracy - for something like churn, missing an actual churner (false negative) is usually worse than flagging someone who wasn't going to leave anyway.

## Running it

```
pip install -r requirements.txt
python3 data/generate_dataset.py
python3 src/data_cleaning.py
python3 sql/run_sql_analysis.py
python3 src/eda.py
python3 src/feature_engineering.py
python3 src/train_model.py
```

Then to predict on a batch of customers:

```
python3 src/predict.py --batch data/sample_customers.csv
```

or check one customer manually:

```
python3 src/predict.py --single --tenure 2 --monthly 95 --total 190 --contract "Month-to-month" --internet "Fiber optic" --tech_support No
```

## Files in here

data/generate_dataset.py builds the raw dataset.
src/data_cleaning.py cleans it.
sql/schema.sql and sql/eda_queries.sql are the SQL side, run through sql/run_sql_analysis.py.
src/eda.py makes the exploratory graphs.
src/feature_engineering.py encodes and scales everything for modeling.
src/train_model.py trains and compares the three models, saves the best one.
src/predict.py is what you actually run to get a prediction.
src/make_screenshots.py turns the console logs into the screenshot images used below.

outputs/graphs has all the charts, outputs/screenshots has the terminal screenshots, outputs/logs has the raw logs from every script.

## Graphs

churn distribution
![](outputs/graphs/eda_churn_distribution.png)

tenure distribution split by churn
![](outputs/graphs/eda_tenure_by_churn.png)

monthly charges by churn status
![](outputs/graphs/eda_monthly_charges_by_churn.png)

churn rate by contract type
![](outputs/graphs/eda_churn_by_contract.png)

churn rate by internet service
![](outputs/graphs/eda_churn_by_internet.png)

churn rate by payment method
![](outputs/graphs/eda_churn_by_payment.png)

correlation heatmap
![](outputs/graphs/eda_correlation_heatmap.png)

model comparison across all three classifiers
![](outputs/graphs/model_comparison.png)

confusion matrix for the final model
![](outputs/graphs/confusion_matrix.png)

ROC curves for all three models
![](outputs/graphs/roc_curves.png)

precision-recall curve for the final model
![](outputs/graphs/precision_recall_curve.png)

top feature importances / coefficients
![](outputs/graphs/feature_importance.png)

## Screenshots

running the SQL analysis
![](outputs/screenshots/01_sql_analysis_console.png)

training and comparing the models
![](outputs/screenshots/02_training_console.png)

running a prediction
![](outputs/screenshots/03_prediction_console.png)

## Tech used

Python, SQL (SQLite), scikit-learn, pandas, numpy, matplotlib, seaborn, joblib.

## What I'd add if I kept going

The recall on the final model isn't great (64%), so there's real room to improve this with better feature engineering or trying SMOTE/other resampling since churn is an imbalanced class. I'd also like to try XGBoost or LightGBM instead of just the sklearn defaults, and eventually test this against a real dataset instead of a generated one to see how much the numbers change.

## License

MIT, do whatever you want with it.
