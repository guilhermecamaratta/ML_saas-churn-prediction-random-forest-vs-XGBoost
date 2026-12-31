# Can we predict which customers will leave?

**Random Forest vs XGBoost vs Neural Network, tested on real telecom customers**

📘 **Full project guide (PDF, 10 pages):** [English](docs/churn-project-guide.pdf) · [Português](docs/guia-do-projeto-churn.pdf)<br>
It explains the data, how each model works, every metric, the results and what each file does. You do not need any previous knowledge.

When a customer leaves a company, we call it **churn**. If a company knows who may leave, it can try to help those customers before it is too late.

In this project, three machine learning models try to predict churn with **real data from 3,150 customers of a phone company in Iran**. In this data, 495 customers left. The models look at how each person used the phone during **months 1 to 9**. Then they predict who will have left by the **end of month 12**.

**Two models are made of decision trees** (Random Forest and XGBoost), and **one is a neural network** (MLP). [See the difference](#which-model-is-a-neural-network).

## Which model performed best?

**XGBoost performed best in our test.** It found **85 of the 102 customers who left** (recall of 83.3%), and **85 of its 113 alerts were right** (precision of 75.2%).

![Bar chart titled "XGBoost performed best in this test". Random Forest: precision 67.9%, recall 93.1%, F1 0.785. XGBoost: precision 75.2%, recall 83.3%, F1 0.791. Neural network: precision 68.1%, recall 90.2%, F1 0.776.](showcase/visuals/model_comparison.png)

- **Precision** (blue): when the model raises an alert, how often is it right?
- **Recall** (yellow): of all the customers who left, how many did the model find?
- **F1 score:** one number that combines both. It is high only when both are high.

| Model | What it did best | What it did worse |
| --- | --- | --- |
| 🏆 **XGBoost** | Best balance, and the fewest false alarms (28) | Missed 17 customers who left |
| **Random Forest** | Found the most customers who left (95 of 102) | Most false alarms (45) |
| **Neural network (MLP)** | Found 92 of 102 customers who left | 43 false alarms, and the lowest F1 score |

**Is the victory big?** No, it is small. When we repeated the experiment with 20 different groups of customers, the neural network did as well as XGBoost. So XGBoost won this test, but we cannot say that it is always better. [See why](#can-we-trust-these-numbers).

**On this page:** [Best model](#which-model-performed-best) · [Trees or neural network?](#which-model-is-a-neural-network) · [Watch the models](#watch-the-models-make-a-prediction) · [What we did](#what-we-did-step-by-step) · [Results](#results-on-the-test-customers) · [Can we trust it?](#can-we-trust-these-numbers) · [Run it](#run-it-yourself)

## Which model is a neural network?

**Only the MLP is a neural network.** Random Forest and XGBoost do **not** use neural networks. They are groups of decision trees.

| Model | Neural network? | What it is made of | How it reaches an answer |
| --- | --- | --- | --- |
| **Random Forest** | No | 120 decision trees that work separately | Takes the **average** of all the trees |
| **XGBoost** | No | 300 small decision trees that work one after another | **Adds** the corrections of all the trees |
| **MLP** | **Yes** | 96 artificial neurons in two layers, plus one final neuron | Passes **signals** from layer to layer |

**What is the difference?**

- A **decision tree** asks yes-or-no questions, such as "Did this customer make more than 34 calls?". You can read the questions and follow the path.
- A **neural network** asks no questions. It multiplies and adds numbers many times. This makes it harder to explain in words.

The three models learn from the same customers, but they work **separately**. No model uses the answer of another one. We included both types to see if a neural network could beat the trees on this data.

## Watch the models make a prediction

The three animations show the same real customer, **C1623**. This customer spent little time on calls, had 18 call failures and never complained. Will this person leave?

### Random Forest: many trees vote

A **decision tree** is a list of simple questions, such as "Did this customer use the phone for more than 2,686 seconds?". Each answer leads to the next question, and the last step gives a risk.

One tree can easily be wrong. Random Forest asks **120 different trees** and takes the average.

![Animation: 120 decision trees look at one customer, and the average risk becomes 58.3%.](showcase/visuals/random_forest.gif)

**How to watch it:** on the left, the bright path shows the answers for this customer. On the right, each dot is one tree, and a bright dot means high risk. The line shows the average, which ends at **58.3%**.

### XGBoost: each tree corrects the last result

XGBoost also uses trees, but they work as a team, one after another. It starts with the same risk for everyone. Then each new tree moves the risk a little up or down.

![Animation: 300 small trees change the risk of the same customer from 15.5% to 80.8%.](showcase/visuals/xgboost.gif)

**How to watch it:** red bars increase the risk, and blue bars reduce it. This customer starts at 15.5% and, after **300 trees**, ends at **80.8%**.

### Neural network (MLP): signals pass through layers

An **MLP** (multilayer perceptron) is a simple type of neural network. Its small parts are called **neurons**. Each neuron does an easy calculation:

1. It multiplies each number it receives by a **weight**. The weight says how important that number is.
2. It adds everything up.
3. If the total is above zero, the neuron switches on and sends a signal. If not, it stays off.

![Animation: nine facts about one customer pass through 64 neurons, then 32 neurons, then one final neuron. The risk ends at 8.0%.](showcase/visuals/mlp.gif)

**How to watch it:** the nine facts enter on the left. A bright circle is a neuron with a strong signal, and an empty circle is off. At the end, red neurons increase the risk and blue neurons reduce it. The bar on the right ends at **8.0%**, below the alert line of 21.3%.

**How did it learn the weights?** At first, the weights are random, so the answers are bad. The network compares its answers with what really happened and changes each weight a little. It went through all the training customers **376 times** before it stopped improving.

### What really happened to this customer?

The customer **left**.

| Model | Predicted risk | Alert starts at | Alert? | Was it right? |
| --- | ---: | ---: | --- | --- |
| Random Forest | 58.3% | 24.2% | Yes | ✅ Yes |
| XGBoost | 80.8% | 35.6% | Yes | ✅ Yes |
| MLP | 8.0% | 21.3% | No | ❌ No |

The neural network was wrong about this person, but one customer does not show which model is better. In the full test, it found 92 of the 102 customers who left.

## What we did, step by step

**1. We chose nine facts about each customer.** They are call failures, complaints, months as a customer, charge level, seconds of calls, number of calls, number of text messages, number of different people called, and type of plan. The [data dictionary](DATA_DICTIONARY.md) explains each one.

**2. We divided the customers into three groups.** It works like school: you study, you practise, and then you take an exam with new questions.

| Group | Customers | Left | Why we need it |
| --- | ---: | ---: | --- |
| **Train** | 1,886 | 293 | The models learn from these customers. |
| **Validation** | 621 | 100 | We compare settings and choose the alert cutoffs. |
| **Test** | 643 | 102 | The final exam. We use it only once, at the end. |

Some customers have exactly the same nine values. We always kept them in the same group. If not, the model could see a "copy" of an exam question while studying.

**3. We tried different settings for each model.** We used only the validation group to choose the best ones.

**4. We chose when to raise an alert.** Each model gives a risk from 0% to 100%. The **cutoff** is the point where the risk becomes an alert. We chose the cutoff with the best F1 score on the validation group.

**5. We used the test group at the end.** We did not change any choice after we saw the test results.

## Results on the test customers

The test group has **643 customers**, and **102 of them left**.

### The three most important numbers

| Metric | Random Forest | XGBoost | MLP | What it tells us |
| --- | ---: | ---: | ---: | --- |
| **Precision** | 67.9% | 75.2% | 68.1% | When the model raises an alert, how often is it right? |
| **Recall** | 93.1% | 83.3% | 90.2% | Of all the customers who left, how many did the model find? |
| **F1 score** | 0.785 | 0.791 | 0.776 | One number that combines precision and recall. It is high only when both are high. The maximum is 1. |

**An example with XGBoost:**

- It raised 113 alerts, and 85 were right. 85 ÷ 113 = **75.2% precision**.
- 102 customers left, and it found 85 of them. 85 ÷ 102 = **83.3% recall**.

**Precision and recall usually pull in opposite directions.** With more alerts, you find more customers who will leave, but you also make more mistakes. Random Forest shows this well: it found more customers (95), but it also made more false alarms (45).

### What happened to each group of customers?

This table is called a **confusion matrix**. It counts every correct decision and every mistake.

| What happened | Random Forest | XGBoost | MLP |
| --- | ---: | ---: | ---: |
| ✅ Alert, and the customer left (true positive) | 95 | 85 | 92 |
| ⚠️ Alert, but the customer stayed (false positive) | 45 | 28 | 43 |
| ❌ No alert, but the customer left (false negative) | 7 | 17 | 10 |
| ✅ No alert, and the customer stayed (true negative) | 496 | 513 | 498 |

### Other metrics

| Metric | Random Forest | XGBoost | MLP | What it tells us |
| --- | ---: | ---: | ---: | --- |
| **Accuracy** | 91.9% | 93.0% | 91.8% | How many decisions were right in total? Be careful: saying "everybody stays" gives 84.1% and finds nobody. **Higher is better.** |
| **AP (area under the precision–recall curve)** | 0.846 | 0.878 | 0.870 | Put customers in order, from highest to lowest risk. Are the ones who left near the top? A random order gives about 0.16, and a perfect order gives 1. **Higher is better.** |
| **ROC AUC** | 0.967 | 0.974 | 0.972 | Take one customer who left and one who stayed. How often does the model give a higher risk to the one who left? 0.5 is like flipping a coin, and 1 is perfect. **Higher is better.** |
| **Log loss** | 0.161 | 0.146 | 0.156 | Are the probabilities good? A model that is very sure and wrong gets a big penalty. **Lower is better.** |
| **Brier score** | 0.051 | 0.048 | 0.049 | How far is each probability from what happened (1 = left, 0 = stayed)? Giving everyone the average risk scores 0.133. **Lower is better.** |
| **Alert cutoff** | 24.2% | 35.6% | 21.3% | The model raises an alert when the risk is at or above this value. We chose it with the validation group. |

### The results in two charts

**Chart 1: precision and recall together.** Each line shows what happens when we change the cutoff. A line closer to the top right corner is better. The dots show the cutoffs we chose.

![Line chart: precision and recall of the three models. The lines are close to each other.](showcase/visuals/precision_recall.png)

**Chart 2: can we believe the percentages?** If a model says "50% risk" for a group, about half of that group should leave. Points near the dashed line are good.

![Line chart: predicted risk compared with the real share of customers who left, in ten groups.](showcase/visuals/calibration.png)

### Is XGBoost really the best model?

**It was the best in this test, but only by a little.** XGBoost has the best value in every metric above except recall. The differences between the models are small enough to be luck.

**The files say "selected model: MLP". Why?** Before the test, we had to choose one model using only the validation group. There, the neural network had the best AP score (Random Forest 0.852, XGBoost 0.871, MLP 0.881). Then XGBoost did better in the test. We did not change our choice, because choosing after the exam would not be fair.

In real life, the choice depends on the cost of each mistake:

- If losing a customer is very expensive, prefer **high recall**.
- If each contact is expensive, prefer **high precision**.

## Can we trust these numbers?

**The test is small.** Only 102 test customers left, so a few people can change the result. These are the likely ranges (95% intervals):

| Model | Precision | Recall |
| --- | ---: | ---: |
| Random Forest | 61% to 76% | 88% to 98% |
| XGBoost | 67% to 87% | 75% to 91% |
| MLP | 61% to 76% | 83% to 95% |

**We repeated everything 20 times.** Each time, we divided the customers in a different way. The average results stayed above 75%, but not every single try did:

| Model | Precision (mean of 20) | Recall (mean of 20) | Tries with both at 75% or more |
| --- | ---: | ---: | ---: |
| Random Forest | 76.8% | 84.7% | 12 of 20 |
| XGBoost | 82.0% | 80.6% | 14 of 20 |
| MLP | 79.4% | 84.0% | 14 of 20 |

**There are also things this project cannot tell us:**

- **Will it work in future months?** We do not know. The file has no dates for each customer, so we could not train on the past and test on later months.
- **Will it work for another company?** We do not know. All the data comes from one phone company.
- **Is the test a little easy?** Maybe. Identical customers stayed in the same group, but very similar customers can be in different groups.
- **Why do customers leave?** The models find patterns, not causes. They also cannot say if a call or a discount would make someone stay.

## Run it yourself

You need Python 3.12. On Windows, run these commands in the project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

On macOS or Linux, use `python3.12 -m venv .venv` and then `.venv/bin/python` in the other commands.

The program downloads the data, trains the models and creates the charts. Then open `runs/iranian_churn/results/dashboard.html` in your browser to see each test customer. You can also download this project and open [showcase/dashboard.html](showcase/dashboard.html) without running anything.

| Command (use the Python from `.venv`) | What it does |
| --- | --- |
| `python stability.py` | Repeats the experiment 20 times with different groups. |
| `python score_customers.py customers.csv scores.csv` | Predicts the risk of new customers. |
| `python -m unittest discover -s tests -v` | Checks that the code follows the rules above. |
| `python publish_examples.py` | Updates the `showcase` folder after `run.py` and `stability.py`. |

## For technical readers

- **Split:** about 60/20/20, stratified by churn and grouped by identical inputs, with seed 42. Every row is in [splits.csv](showcase/splits.csv).
- **Selection:** highest validation AP for settings and model, highest validation F1 for the cutoff. The models are not refitted on validation. The grids are in [models.py](models.py).
- **Normalization:** only the MLP needs it. The scaler learns from the training group only.
- **Why an MLP:** the file has one row of totals per customer. There is no monthly sequence for a recurrent network.
- **Intervals:** 1,000 bootstrap samples of customer profiles from the test group. The 95% interval for the MLP's AP lead includes zero against both tree models.
- **Repeated splits:** seeds 42 to 61, with settings and cutoffs chosen again each time. The test groups overlap, so they are not independent.
- **Unused columns:** Age Group, Age, Status and Customer Value.

Settings chosen:

- **Random Forest:** `max_depth=None`, `max_features=6`, `min_samples_leaf=1`
- **XGBoost:** `learning_rate=0.05`, `max_depth=5`, `min_child_weight=1`, `n_estimators=300`
- **MLP:** `alpha=0.01`, `hidden_layer_sizes=[64, 32]`, `max_iter=500`

More files: project guide in [English](docs/churn-project-guide.pdf) and [Portuguese](docs/guia-do-projeto-churn.pdf) · [all metrics](showcase/metrics.json) · [test predictions](showcase/test_predictions.csv) · [learning guide](LEARNING_GUIDE.md) · [tree details for C1623](showcase/visuals/customer_trace.json)

## Data source and license

Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5JW3Z

[Official page](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset) · [Download](https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip) · License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected nine inputs, cleaned the column names, and added row IDs, groups and predictions.
