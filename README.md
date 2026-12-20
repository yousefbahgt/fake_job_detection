# Fake Job Posting Detection

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue)

Detecting fraudulent job ads with TF-IDF features, class-imbalance handling, stacking ensembles and frozen DistilBERT embeddings. Built for the Samsung Innovation Campus Data Analytics track.

The best model, a stacking ensemble, reaches **F1 0.850** (precision 0.950, recall 0.769) on a held-out test set where only 4.8% of postings are fake.

## The problem

Fake job posts are used to collect personal and financial details from applicants. The task here is binary classification: `0` for a legitimate posting, `1` for a fraudulent one.

With 866 fraudulent postings out of 17,880, a model that always says "legitimate" scores 95% accuracy and catches nothing. That is why every comparison below uses precision, recall, F1 and ROC-AUC, and accuracy is only reported for completeness.

## Dataset

[Real / Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) on Kaggle, based on the Employment Scam Aegean Dataset (EMSCAD). It has 17,880 postings and 18 attributes: free text (title, company profile, description, requirements, benefits), categorical fields (employment type, experience, education, industry, function, location, department, salary range) and binary flags (telecommuting, company logo, screening questions).

The CSV is not included. Download `fake_job_postings.csv` and put it next to the notebook.

## Preprocessing

One shared pipeline feeds every experiment:

- Missing values filled with `"Unknown"`.
- Text cleaned: HTML tags, URLs, emails, punctuation and extra whitespace removed, then lowercased.
- Main text fields concatenated into one document.
- Extra features for text length, whether salary, location, company profile and benefits are given, and a `missing_fields_count`.

All experiments share an 80/20 stratified train/test split with `random_state=42`. Oversampling is applied to the training data only, and decision thresholds are tuned on a validation split carved out of the training set, never on the test set.

## Experiments

1. **Classical ML.** TF-IDF on text plus categorical and numeric features, across several classifiers. Logistic Regression was best at F1 0.720.
2. **Richer text context.** Using `title + description + requirements + benefits` as the TF-IDF document raised Logistic Regression to F1 0.822.
3. **Imbalance handling.** Random oversampling (ROS) and SMOTE on the training split. Logistic Regression with ROS reached F1 0.832 (precision 0.863, recall 0.803). SMOTE gave the same F1 with higher precision (0.883) and lower recall (0.786).
4. **Ensembles.** Hard voting and stacking. The stacking model combines Logistic Regression + ROS, Linear SVC + ROS, Random Forest + SMOTE and XGBoost + SMOTE, with a Logistic Regression meta-learner.
5. **Frozen DistilBERT.** Job text goes through a frozen DistilBERT, gets mean-pooled into a vector and is joined with the numeric features. XGBoost with a tuned threshold was the best classifier on top.

## Results

Test-set scores of the best model from each experiment:

| Experiment | Best model | F1 | Recall | Precision | ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: |
| Classical ML | Logistic Regression | 0.720 | 0.734 | 0.706 | 0.946 |
| Text + numeric | Logistic Regression | 0.822 | 0.803 | 0.842 | 0.983 |
| Imbalance handling | Logistic Regression + ROS | 0.832 | 0.803 | 0.863 | 0.985 |
| Ensemble | **Stacking** | **0.850** | 0.769 | **0.950** | 0.983 |
| Frozen transformer | DistilBERT + XGBoost | 0.773 | 0.688 | 0.881 | 0.982 |

The frozen DistilBERT model had a PR-AUC of 0.866.

What the results say:

- Stacking has the best F1, mostly through precision. It flags fewer real jobs as fake, but it misses about 23% of the fake ones.
- Logistic Regression + ROS is almost as good (F1 0.832) and catches more fakes (recall 0.803). It is one model instead of four, which makes it the easier choice to deploy and explain.
- Frozen DistilBERT embeddings did worse than TF-IDF here. Fine-tuning the transformer instead of freezing it is the obvious next experiment.

## Limitations

- All five experiments were compared on the same test set, so the winning score is slightly optimistic. A final check on data the comparison never touched would give a cleaner number.
- The dataset comes from one source and one period. Scam wording changes over time, so performance on current job boards is unknown.
- DistilBERT was used frozen, so the transformer result is a lower bound for that family of models.

## How to run

```bash
git clone https://github.com/yousefbahgt/fake_job_detection.git
cd fake_job_detection
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt jupyter
# download fake_job_postings.csv from Kaggle into this folder
jupyter notebook Fake_Job_Detection_project.ipynb
```

The DistilBERT experiment runs much faster on a GPU (Colab or Kaggle work fine).

## Repository contents

```text
fake_job_detection/
├── Fake_Job_Detection_project.ipynb      all experiments, with outputs
├── Fake_Job_Posting_Detection_Report.pdf written report
├── Fake_Job_Detection_Presentation.pptx  presentation slides
├── requirements.txt
└── LICENSE
```

## License

MIT. The dataset keeps its own license on Kaggle.
