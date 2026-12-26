# Student Performance Prediction

Predicting whether a student passes (final grade >= 10) and what their final grade will be, using demographic, family and study-habit data. Built as a course project for the AI / Deep Learning module.

**Live demo:** [ahmed-student-performance.streamlit.app](https://ahmed-student-performance.streamlit.app). Change a student's inputs in the sidebar and all six models answer straight away.

## What is in here

| File | What it is |
| --- | --- |
| `student_performance.ipynb` | The full analysis: cleaning, exploration, correlation, outliers, encoding, then six models |
| `streamlit_app.py` | The web version of the app, the one behind the live demo |
| `app.py` | The same app as a desktop program (Tkinter), for running offline |
| `student.csv` | The dataset, 1,044 rows and 22 columns |

## The data

The notebook and app use the included [`student.csv`](./student.csv). It combines 395 Mathematics records and 649 Portuguese records from the [UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student), also available on Kaggle as [Student Alcohol Consumption](https://www.kaggle.com/datasets/uciml/student-alcohol-consumption).

The included CSV keeps selected columns, renames fields and category labels, and adds a `subject` column. Some students appear in both subjects. The target, `final_grade` (0 to 20), comes from the original `G3` column. Use the included CSV to run the project because the original files have a different layout.

## Models and results

These results come from running `student_performance.ipynb` on the included `student.csv`. Each task uses a 209-record test set, with separate splits for classification and regression.

**Classification (pass / fail)**

Precision, recall and F1 in this table are for the Pass class.

| Model | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Logistic Regression | 79.9% | 81.7% | 95.7% | 0.881 |
| Naive Bayes (Gaussian) | 76.6% | 82.8% | 88.3% | 0.855 |
| Decision Tree | 68.9% | 86.0% | 71.8% | 0.783 |

Always predicting Pass would score 78.0% on this test set. Logistic Regression improves on that by about 2 percentage points, but identifies only 11 of 46 failing records (24% Fail recall). The Decision Tree catches 27 of 46 (59%) but has lower overall accuracy. These results do not support using the models to flag students at risk.

**Regression (final grade, 0-20)**

| Model | MAE | RMSE | R² |
| --- | --- | --- | --- |
| Linear Regression | 2.662 | 3.663 | 0.132 |
| Polynomial Regression (degree 2) | 2.760 | 3.763 | 0.084 |

Linear Regression performs better on all three test metrics. Both R² scores are low, so the predicted grades should be treated as rough estimates.

**Clustering**

K-Means with K = 3 groups the students into three profiles, using the same seven numeric features as the app: past class failures, weekly study time, parents' education, school absences, going out with friends, and workday alcohol consumption. The final grade is not used to build the clusters; it is only used to describe them afterwards.

| Cluster | Students | Avg final grade | Pass rate | Profile |
| --- | --- | --- | --- | --- |
| 0 | 474 | 11.27 | 80% | Low parents' education, few past failures |
| 1 | 396 | 12.49 | 87% | Highest parents' education, fewest past failures |
| 2 | 174 | 8.93 | 51% | Most past failures and absences, most going out, highest workday alcohol |

The silhouette score is 0.193, so the groups overlap heavily and are rough profiles rather than distinct student types. K = 3 was chosen because the groups stay the same across random seeds and each one is large enough to describe, not because it scored best: the silhouette has no clear peak and reaches 0.220 at K = 5.

Cluster numbers are K-Means labels, not a ranking.

## What the data says

- Past class failures is the strongest signal, with a correlation of -0.38 and 34% of the decision tree's importance.
- Weekly study time and parents' education are the main positive drivers.
- Students with 11 or more absences average below the pass mark.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook student_performance.ipynb
streamlit run streamlit_app.py
python app.py
```

`streamlit run` opens the web version on your machine. `python app.py` opens the desktop version, which needs Tkinter: on Windows it ships with Python, on Linux install `python3-tk`.

## Results

![Model comparison](./sp-model-comparison.png)

Accuracy and F1 for the three classifiers.

![Elbow method and silhouette score](./sp-elbow-silhouette.png)

Choosing k with the elbow method and the silhouette score.


![K-means student clusters](./sp-kmeans-clusters.png)

The three student profiles on the first two PCA components.


## Authors

Ahmed Kamal 
