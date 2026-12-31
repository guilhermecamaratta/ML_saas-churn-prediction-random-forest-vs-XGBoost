# From phone use to a churn score

## 1. The question

You have nine months of totals for a phone customer: calls, messages, failures, complaints. Will this customer have left three months later? The target `Churn` holds the answer for each customer, so a model can learn from some of them and be checked on others. [Column meanings](DATA_DICTIONARY.md)

## 2. Three ways to learn

**Random Forest** builds many decision trees on different samples of customers. Each tree asks questions such as "2,686 seconds of use or fewer?". The final risk is the average of the trees. For customer C1623 the first three trees said 100%, 100% and 0%, an average of 66.7%. After 120 trees it was 58.3%.

**XGBoost** builds trees in sequence. Each one nudges the current estimate up or down. The same customer started at 15.5% and reached 80.8% after 300 trees. [Every step](showcase/visuals/customer_trace.json)

**The MLP** is the only neural network of the three. Random Forest and XGBoost are groups of decision trees. The MLP asks no questions; it passes numbers through layers. [Watch it](showcase/visuals/mlp.gif)

It is a neural network for tables. It combines the nine inputs through layers of small units. Inputs have very different sizes (seconds reach thousands, complaints are 0 or 1), so they are standardized first. The averages used for that come only from training customers. The MLP gave this customer 8.0%: models with similar overall scores can disagree on one person. This customer did leave.

## 3. Three groups of customers

- **Training** teaches the models.
- **Validation** chooses the settings, the alert cutoff and the selected model.
- **Test** is opened once, at the end.

Some rows are copies of others. If one copy were in training and another in the test, the model could recognize it instead of predicting. Identical profiles therefore stay in the same group.

## 4. Precision and recall

Imagine 100 customers left and the model flags 120 people, 90 of whom really left.

- **Precision** is 90 / 120 = 75%: how much you can trust an alert.
- **Recall** is 90 / 100 = 90%: how many of those who left you found.

Lowering the cutoff flags more people. Recall rises and precision usually falls. This project picks the cutoff with the best F1, which balances both. A company might prefer another point if a missed customer costs more than an unnecessary call. [Metric explanations](README.md#results-on-the-test-customers)

## 5. What to be careful about

One test with about 100 customers who left can be lucky or unlucky. That is why the README also shows intervals and repeated splits. And since the file has no dates, nobody can use it to check how a model holds up in later months.
