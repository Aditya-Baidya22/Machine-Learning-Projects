# Problem Set 02: Term Deposit Prediction Using Logistic Regression

## Objective

The goal of this problem set was to predict whether a bank customer would subscribe to a term deposit (`yes` or `no`). I used Logistic Regression for the classification task.

## Dataset

The notebook used `bank-full.csv` from the supplied ZIP file. It contains **45,211 rows and 17 columns**: 16 input features and the target column `y`.

There were no empty values and no duplicate rows. Some fields use `unknown` as a category. The counts of these entries were 288 for `job`, 1,857 for `education`, 13,020 for `contact` and 36,959 for `poutcome`. I kept `unknown` as a category rather than treating it as an empty value.

The target classes are imbalanced:

| Subscription | Customers | Share |
|---|---:|---:|
| No | 39,922 | 88.3% |
| Yes | 5,289 | 11.7% |

The dataset is not included in this repository. The notebook reads the ZIP file from `My Drive/My_Assignment` in Google Drive.

## Approach and Methodology

I first checked the column types, missing values, duplicate rows, `unknown` entries and target distribution. The data was then split into 80% for training and 20% for testing using stratification, so the proportion of `yes` and `no` cases stayed similar in both sets. This gave 36,168 training rows and 9,043 test rows. The split used `random_state=42`.

I excluded `duration` from the main model. It records the length of the phone call and is only known after the call has finished. Since the aim is to predict subscription before calling a customer, using this column would give the model information that would not be available at prediction time. The notebook also tests a model with `duration` for comparison only.

Preprocessing and classification were combined in a Scikit-learn Pipeline. Numerical features were imputed with the median and standardised. Categorical features were imputed with the most frequent value and one-hot encoded. The pipeline was fitted on the training data. The Logistic Regression model used `class_weight="balanced"` to give more weight to the less common `yes` class.

I used 5-fold stratified cross-validation on the training data. The final evaluation was done on the separate test set, using a prediction threshold of 0.5 and `yes` as the positive class.

## Findings

For the main model (with class weights and without `duration`), the test results were:

| Metric | 5-fold cross-validation (mean ± std) | Test set |
|---|---:|---:|
| Accuracy | 0.7550 ± 0.0055 | 0.7548 |
| Precision (`yes`) | 0.2660 ± 0.0040 | 0.2662 |
| Recall (`yes`) | 0.6218 ± 0.0101 | 0.6238 |
| F1-score (`yes`) | 0.3726 ± 0.0033 | 0.3732 |
| ROC-AUC | 0.7637 ± 0.0032 | 0.7722 |

The test confusion matrix was:

| Actual class | Predicted no | Predicted yes |
|---|---:|---:|
| No | 6,166 | 1,819 |
| Yes | 398 | 660 |

The model found 660 of the 1,058 customers who subscribed, but missed 398. It predicted `yes` for 2,479 customers; 660 of them actually subscribed. This gives a recall of 62.38%, but precision is only 26.62% because 1,819 customers were incorrectly flagged as likely to subscribe.

The accuracy is lower than the 88.30% baseline from always predicting `no`. However, that baseline does not find any subscribers at all. The comparison below shows why accuracy alone is not enough for this imbalanced dataset:

| Model | Accuracy | Precision (`yes`) | Recall (`yes`) | F1-score (`yes`) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Always predict `no` | 0.8830 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Main model (class weights, no `duration`) | 0.7548 | 0.2662 | 0.6238 | 0.3732 | 0.7722 |
| No class weights, no `duration` | 0.8933 | 0.6632 | 0.1786 | 0.2815 | 0.7717 |
| With `duration` (comparison only) | 0.8457 | 0.4182 | 0.8147 | 0.5527 | 0.9079 |

Without class weights, the model had higher accuracy and precision, but it found only 17.86% of the subscribers. Using class weights increased recall to 62.38%, while precision decreased. The model with `duration` produced a higher ROC-AUC, but that result is not suitable for the main task because call duration is not known before the call.

The largest positive coefficients included a successful previous campaign (1.68) and the months March (1.22), October (0.93), December (0.85) and September (0.79). Some of the larger negative coefficients were for January (-1.05), November (-0.79), August (-0.74), unknown contact type (-0.71) and a failed previous campaign (-0.66). These values show relationships learned by this model; they do not prove that these factors cause a customer to subscribe.

The test scores were close to the cross-validation averages in this run. This is a useful consistency check, but it does not guarantee the same performance on future customers.

## Limitations

- The target is imbalanced, and the model still produces many false positive predictions.
- The threshold was kept at 0.5. A different threshold may give a more suitable balance between precision and recall.
- The random train/test split does not show how the model would perform on data from a later campaign period.
- `pdays = -1` is a special value indicating that the customer was not previously contacted. The current model treats it as a numerical value.
- Features such as contact type, day and month assume that the bank has already planned the call.
- Logistic Regression models linear relationships in the log-odds unless additional features or transformations are introduced.

## Conclusion

The main Logistic Regression model achieved a test ROC-AUC of 0.7722 and found about 62% of the customers who subscribed. However, its precision was 26.62%, so many customers predicted as subscribers did not subscribe. In this project, class weights helped the model find more subscribers, but they also increased false positives. The model may be useful for ranking or prioritising customers for calls, rather than making a final decision by itself. The best threshold would depend on the cost of contacting customers and the value of a subscription.

## How to Run

1. Upload `Problem_Set_02_Logistic_Regression.ipynb` to Google Colab.
2. Place the dataset ZIP file in `My Drive/My_Assignment` in Google Drive.
3. Choose **Runtime → Run all** and allow the notebook to access Google Drive.
