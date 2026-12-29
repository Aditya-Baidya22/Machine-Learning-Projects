# Problem Set 02: Term Deposit Prediction Using Logistic Regression

## Objective

In this problem set, I used Logistic Regression to predict whether a bank customer will subscribe to a term deposit (`yes` or `no`). The code is in `Problem_Set_02_Logistic_Regression.ipynb`.

## Dataset

I used `bank-full.csv` from the given ZIP file. It has 45,211 rows and 17 columns: 16 input features and the target column `y`. The features include information such as customer demographics and account details.

There were no empty values or duplicate rows. Some columns use `unknown` as a value. It appears 288 times in `job`, 1,857 times in `education`, 13,020 times in `contact` and 36,959 times in `poutcome`. I kept `unknown` as a separate category instead of treating it as a missing value.

The target classes are imbalanced. There are 39,922 customers (88.3%) who did not subscribe and 5,289 customers (11.7%) who did.

The dataset is not included in this repository. The notebook reads the ZIP file from `My Drive/My_Assignment` in Google Drive.

## Approach and Methodology

### Data Checking and Splitting

I first checked the column types, missing values, duplicate rows, `unknown` entries and target distribution. Then I split the data into 80% training and 20% testing using `random_state=42`. I used a stratified split so that both sets have a similar proportion of `yes` and `no` cases. This gave 36,168 training rows and 9,043 test rows.

### Excluding `duration`

The `duration` column is the length of the phone call, so it is only known after the call has finished. My aim was to predict the result before calling a customer, and this value would not be available at that time. Using it would cause data leakage, so I excluded it from the main model.

I also trained a model with `duration`, but only to compare the results.

### Preprocessing and Model

I combined preprocessing and Logistic Regression in a Scikit-learn Pipeline. Numerical features were imputed with the median and standardised. Categorical features were imputed with the most frequent value and one-hot encoded. The pipeline was fitted on training data.

Since there are far fewer `yes` cases, I used `class_weight="balanced"` to give this class more weight.

### Evaluation

I used 5-fold stratified cross-validation on the training data and then evaluated the model on the separate test set. The prediction threshold was 0.5 and `yes` was the positive class. I measured accuracy, precision, recall, F1-score, ROC-AUC and the confusion matrix.

## Findings

### Main Model Results

The main model uses class weights and does not use `duration`.

In cross-validation, the mean accuracy was 0.7550 ± 0.0055, precision was 0.2660 ± 0.0040, recall was 0.6218 ± 0.0101, F1-score was 0.3726 ± 0.0033 and ROC-AUC was 0.7637 ± 0.0032. The value after ± is the standard deviation.

On the test set, the accuracy was 0.7548, precision was 0.2662, recall was 0.6238, F1-score was 0.3732 and ROC-AUC was 0.7722.

The test scores were close to the cross-validation averages. This is a useful consistency check, but it does not guarantee the same performance on future customers.

### Confusion Matrix

In the test set, 1,058 customers had subscribed. The model found 660 of them and missed 398. Out of 7,985 customers who did not subscribe, it correctly predicted 6,166 and wrongly predicted `yes` for 1,819.

Altogether, the model predicted `yes` for 2,479 customers, but only 660 of them actually subscribed. This is why the recall is 62.38% while the precision is only 26.62%.

### Model Comparison

Always predicting `no` gives an accuracy of 0.8830, which is higher than the main model. Its precision, recall and F1-score are all 0.0000 and its ROC-AUC is 0.5000, because it does not find any subscribers. This shows that accuracy alone is not enough for this imbalanced dataset.

The model without class weights and without `duration` had an accuracy of 0.8933, precision of 0.6632, recall of 0.1786, F1-score of 0.2815 and ROC-AUC of 0.7717. Its accuracy and precision were higher than the main model, but it found only 17.86% of the subscribers. Using class weights increased the recall to 62.38%, but decreased the precision.

The model with `duration` had an accuracy of 0.8457, precision of 0.4182, recall of 0.8147, F1-score of 0.5527 and ROC-AUC of 0.9079. These scores are higher than the main model, but they cannot be expected when predicting before a call. So this model is only for comparison.

### Important Features

The large positive coefficients included a successful previous campaign (1.68) and the months March (1.22), October (0.93), December (0.85) and September (0.79). Some of the larger negative coefficients were for January (-1.05), November (-0.79), August (-0.74), unknown contact type (-0.71) and a failed previous campaign (-0.66).

These are relationships learned by the model. They do not prove that these factors cause a customer to subscribe.

## Limitations

- The target is imbalanced, and the model still makes many false positive predictions.
- The threshold was kept at 0.5. A different threshold may give a better balance between precision and recall.
- The random train-test split does not show how the model would perform on a later campaign.
- `pdays = -1` means the customer was not previously contacted, but the model treats it as a normal number.
- Features such as contact type, day and month assume that the bank has already planned the call.
- Logistic Regression assumes a linear relationship with the log-odds unless new features or transformations are added.

## Conclusion

The main Logistic Regression model got a test ROC-AUC of 0.7722 and found about 62% of the customers who subscribed. Its precision was only 26.62%, so many customers predicted as subscribers did not subscribe. Class weights helped to find more subscribers, but also increased false positives. The model may be useful for deciding which customers to call first, but it should not make the final decision by itself. The best threshold would depend on the cost of calling a customer and the value of a subscription.
