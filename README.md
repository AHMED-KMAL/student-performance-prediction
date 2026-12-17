# Student Performance Prediction

Predicting whether a student passes (final grade >= 10) and what their final grade will be, using demographic, family and study-habit data. Built as a course project for the AI / Deep Learning module.

## What is in here

| File | What it is |
| --- | --- |
| `student_performance.ipynb` | The full analysis: cleaning, exploration, correlation, outliers, encoding, then six models |
| `app.py` | A desktop app (Tkinter) where you change a student's inputs and see all six models answer live |
| `student.csv` | The dataset, 1,044 rows and 22 columns |

## The data

Each row is one student. The features cover four areas: demographics (age, gender, home area), family background (parents' education, family size, parent status), academic habits (weekly study time, past class failures, absences) and lifestyle (internet access, going out, alcohol consumption, extracurricular activities).

The target is `final_grade`, from 0 to 20, and a student passes at 10 or above. 78% of the students in the data pass.

## Models and results

**Classification (pass / fail)**

| Model | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Logistic Regression | 75.73% | 76.1% | 94.4% | 0.843 |
| Naive Bayes (Gaussian) | 75.24% | 76.6% | 92.3% | 0.837 |
| Decision Tree | 74.28% | 76.5% | 91.5% | 0.834 |

**Regression (final grade, 0-20)**

| Model | MAE | RMSE | R2 |
| --- | --- | --- | --- |
| Linear Regression | 2.640 | 3.599 | 0.127 |
| Polynomial Regression (degree 2) | 2.651 | 3.593 | 0.130 |

**Clustering**

K-Means with K = 4 splits the students into four profiles, with a silhouette score of 0.184. Average grade per cluster runs from 8.41 for the high-risk group to 13.68 for the top performers.

## What the data says

- Past class failures is the strongest signal, with a correlation of -0.38 and 34% of the decision tree's importance.
- Weekly study time and parents' education are the main positive drivers.
- Students with 11 or more absences average below the pass mark.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook student_performance.ipynb
python app.py
```

The app needs Tkinter. On Windows it ships with Python, on Linux install `python3-tk`.

## Results
![Model comparison](./sp-model-comparison.png)

Accuracy and F1 for the three classifiers.

![Elbow method and silhouette score](./sp-elbow-silhouette.png)

Choosing k with the elbow method and the silhouette score.


![K-means student clusters](./sp-kmeans-clusters.png)

The four student profiles on the first two PCA components.


## Authors

Ahmed Mohamed Mahmoud 
