# Medical Insurance Cost Prediction using Multiple Linear Regression

## Objective
An insurance company wants to estimate medical insurance charges for
customers based on their personal and health-related information. This
project builds a **Multiple Linear Regression** model to predict insurance
`charges` using six features: age, sex, BMI, number of children, smoker
status, and region.

## Dataset Link
Medical Cost Personal Insurance Dataset (Kaggle):
https://www.kaggle.com/datasets/mirichoi0218/insurance

*(Dataset is not uploaded to this repo per assignment instructions — download
it from the Kaggle link above and place it as `insurance.csv` in the repo
root before running the notebook.)*

## Libraries Used
- `pandas` – data loading and manipulation
- `numpy` – numerical operations
- `matplotlib` – visualization (actual vs predicted plot)
- `scikit-learn` – train/test split, Linear Regression model, evaluation metrics

## Methodology
1. **Data Understanding** – Loaded the dataset with Pandas, inspected the
   first five records, and identified numerical features (age, bmi,
   children), categorical features (sex, smoker, region), and the target
   variable (charges).
2. **Data Preprocessing** – Checked for missing values (none found).
   Encoded `sex` and `smoker` as binary (0/1), and one-hot encoded `region`
   (dropping the first category to avoid the dummy variable trap). Split
   the data into 80% training and 20% testing sets (`random_state=42`).
3. **Model Development** – Trained a `LinearRegression` model from
   scikit-learn on the training set using all six features, and generated
   predictions on the test set.
4. **Model Evaluation** – Evaluated the model using MAE, MSE, RMSE, and R²,
   and plotted actual vs predicted charges.

## Results

| Metric | Value |
|---|---|
| MAE | 4,181.19 |
| MSE | 33,596,915.85 |
| RMSE | 5,796.28 |
| R² Score | 0.7836 |

**Model coefficients:**

| Feature | Coefficient |
|---|---|
| age | 256.98 |
| sex | 18.59 |
| bmi | 337.09 |
| children | 425.28 |
| smoker | 23,651.13 |
| region_northwest | -370.68 |
| region_southeast | -657.86 |
| region_southwest | -809.80 |

**Observations:**
1. The model achieves an R² of ~0.78, meaning the six features together
   explain roughly 78% of the variance in insurance charges.
2. Predictions for non-smokers cluster close to the ideal-fit line, while
   charges for smokers (especially with high BMI) are often
   underestimated, since their true costs jump sharply — a non-linear
   effect a straight-line model can't fully capture.
3. `smoker` has by far the largest coefficient, making it the single
   strongest driver of insurance charges — far more influential than age,
   BMI, or region.

## Conclusion
This project used Multiple Linear Regression to predict medical insurance
charges from six customer attributes: age, sex, BMI, number of children,
smoking status, and region. After encoding categorical variables and
splitting the data 80/20, the trained model achieved an R² score of
approximately 0.78, an MAE of about 4,181, and an RMSE of about 5,796 on
the test set, indicating a reasonably strong fit.

The key finding is that **smoking status is overwhelmingly the strongest
predictor** of insurance charges, followed by BMI, age, and number of
children, while sex and region have comparatively minor effects. This
aligns with real-world expectations, since smoking is strongly linked to
higher long-term healthcare costs.

A key limitation of Linear Regression here is that it assumes a purely
additive, linear relationship between features and charges. In reality,
the effect of BMI on charges is much steeper for smokers than
non-smokers (an interaction effect), and the age/BMI–cost relationship is
not perfectly linear — patterns a linear model cannot fully capture,
leading to underestimated predictions for high-cost patients such as
obese smokers.
