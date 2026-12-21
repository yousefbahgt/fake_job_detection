# Fake Job Posting Detection

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD)
![Hugging Face](https://img.shields.io/badge/Transformers-DistilBERT-FFD21E?logo=huggingface&logoColor=black)
![License](https://img.shields.io/badge/License-MIT-blue)

A model that flags fraudulent job ads, built in eight experiments that go from one-hot features to a fine-tuned transformer. The final model, a fine-tuned DistilBERT, reaches **F1 0.865** with **ROC-AUC 0.989** on a held-out test set where fewer than 5 in 100 postings are fake.

Samsung Innovation Campus, Data Science & AI track. Team: Mohamed Kassab, Hamdy Osama, Yousef Mohamed and Saja Elsayed.

<p align="center"><img src="docs/images/f1_by_experiment.png" width="760" alt="Best F1 score for each of the eight experiments"></p>

## The problem

Fake job posts are used to collect money and personal data from applicants. The task is binary classification: `0` for a legitimate posting, `1` for a fraudulent one.

Only 866 of the 17,880 postings are fraudulent (4.8%). A model that calls everything legitimate would score 95% accuracy and catch nothing, so every model here is ranked by F1 on the fraudulent class, with precision, recall, ROC-AUC and PR-AUC alongside it.

## Dataset

[Real / Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) on Kaggle, built from the Employment Scam Aegean Dataset (EMSCAD). It has 18 attributes per posting:

- **Free text:** title, company profile, description, requirements, benefits
- **Categorical:** employment type, required experience and education, industry, function, location, department, salary range
- **Binary flags:** telecommuting, company logo, screening questions

The CSV is not stored in this repository. Download `fake_job_postings.csv` and place it next to the notebook.

## What the data shows

<table>
<tr>
<td width="50%"><img src="docs/images/missing_fields_distribution.png" alt="Missing fields for real vs fraudulent postings"></td>
<td width="50%"><img src="docs/images/top_industries_fraud_rate.png" alt="Top 10 industries by fraud rate"></td>
</tr>
</table>

- **The company profile is the strongest single signal.** 84% of real postings have one, against 32% of fraudulent ones (r = -0.286).
- **Fraudulent postings leave more fields empty**: 4.66 missing fields on average against 3.88, and they cluster in the 6 to 9 range.
- **They are also shorter.** Median description length is 113 words against 147, and requirements 34 against 63.
- **Salary is listed more often in fake ads** (25.8% vs 15.5%).
- **Fraud concentrates in a few sectors.** Among industries with at least 100 postings, Oil & Energy (38%) and Accounting (36%) have the highest fraud rates.

These findings became the engineered features: `missing_fields_count`, one `has_*` flag per important field, and text-length features.

## Pipeline

1. **Cleaning.** Missing values become `"Unknown"`. Text is lowercased, and HTML tags, URLs, emails, punctuation and extra whitespace are removed. The dataset has no duplicate rows, so all 17,880 postings are kept.
2. **Feature engineering.** Missing-field count, availability flags, text lengths, and combined text fields for TF-IDF and the transformer.
3. **Split.** 80/20 stratified train/test split with `random_state=42`, identical for every experiment so the results are directly comparable.
4. **Leak-free preprocessing.** Encoders, scalers, TF-IDF and resamplers live inside scikit-learn / imbalanced-learn pipelines, so they only ever see training data. Decision thresholds are tuned on a validation split carved out of the training set.

## Experiments

| # | Idea | Best model | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| EX1 | One-hot categorical + numerical features | Random Forest | 0.964 | 0.618 | 0.754 | 0.956 |
| EX2 | Ordinal encoding instead of one-hot | Random Forest | 0.936 | 0.595 | 0.728 | 0.950 |
| EX3 | TF-IDF on job context + categorical + numerical, tuned | Logistic Regression | 0.706 | 0.734 | 0.720 | 0.946 |
| EX4 | TF-IDF on the main text fields + numerical | Logistic Regression | 0.842 | 0.803 | 0.822 | 0.983 |
| EX5 | Oversampling with ROS and SMOTE | Linear SVC + SMOTE | 0.893 | 0.769 | 0.826 | 0.980 |
| EX6 | Hard voting and stacking ensembles | Stacking | 0.950 | 0.769 | 0.850 | 0.983 |
| EX7 | Frozen DistilBERT embeddings + classifiers | XGBoost, tuned threshold | 0.881 | 0.688 | 0.773 | 0.982 |
| EX8 | **DistilBERT fine-tuning** | **DistilBERT** | 0.922 | **0.815** | **0.865** | **0.989** |

All scores are on the same held-out test set (3,576 postings, 173 fraudulent).

**EX1 and EX2: structured features only.** Random Forest does best on categorical and numerical features alone (F1 0.754). Ordinal encoding lowers it to 0.728 and hurts the linear models badly, so one-hot encoding stays.

**EX3 and EX4: adding text.** A short TF-IDF field (title, industry, function) adds little. Switching to the full posting text (title, description, requirements and benefits) is the biggest single jump in the project: Logistic Regression goes from F1 0.720 to 0.822 and ROC-AUC from 0.946 to 0.983.

**EX5: class imbalance.** ROS and SMOTE run inside the pipeline on training folds only. Linear SVC + SMOTE reaches F1 0.826 with precision 0.893. Logistic Regression gets F1 0.824 with either method.

**EX6: ensembles.** A stacking model combines Logistic Regression + ROS, Linear SVC + ROS, Random Forest + SMOTE and XGBoost + SMOTE, with a Logistic Regression meta-learner trained on 5-fold out-of-fold predictions. It reaches F1 0.850 and precision 0.950, the best of the classical approaches. Hard voting is even more precise (0.992) but catches less fraud (recall 0.676).

**EX7: frozen transformer features.** Each text field is embedded with a frozen `distilbert-base-uncased`, mean-pooled, averaged across fields and joined with ten numerical features (778 dimensions). XGBoost with a threshold tuned on a validation split reaches F1 0.773 and PR-AUC 0.866. Frozen general-purpose embeddings trail the tuned TF-IDF stack.

**EX8: fine-tuning.** Training all of DistilBERT on the task changes the picture. The five text fields are joined into one labelled input (`Title: ... Company: ... Description: ...`), truncated to 256 tokens, and trained for 2 epochs (learning rate 2e-5, batch size 8, weight decay 0.01) on a Tesla T4, keeping the best epoch by F1. The result is the best model in the project: **F1 0.865, recall 0.815, ROC-AUC 0.989, PR-AUC 0.912**. Compared with stacking, it catches 8 more fraudulent postings out of 173 at almost the same precision.

## Choosing a model

| Need | Pick | Why |
| --- | --- | --- |
| Best detection | Fine-tuned DistilBERT (EX8) | Highest F1, recall and ROC-AUC |
| CPU-only, no GPU | Stacking (EX6) | F1 0.850 and precision 0.950 with classical models |
| Simple and explainable | Logistic Regression + TF-IDF (EX4/EX5) | F1 around 0.82 from one linear model whose word weights can be inspected |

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

EX1 to EX6 run on a CPU. EX7 and EX8 need a GPU; Kaggle or Colab with a T4 works, and EX8 trains in about 8 minutes there.

## Next steps

- Re-run EX8 with a validation split taken from the training data for epoch selection, and add the numerical features to the fine-tuned model through the `BERTWithNumerical` head already defined in the notebook.
- Try a larger model (DeBERTa, RoBERTa) and longer inputs, since company profiles and descriptions often exceed 256 tokens.
- Package the best model behind a small API with a demo page.

## Repository contents

```text
fake_job_detection/
├── Fake_Job_Detection_project.ipynb      full pipeline: cleaning, EDA, EX1 to EX8, with outputs
├── Fake_Job_Posting_Detection_Report.pdf written report
├── Fake_Job_Detection_Presentation.pptx  presentation slides
├── docs/images/                          figures used in this README
├── requirements.txt
└── LICENSE
```

## Team

Mohamed Kassab, Hamdy Osama, Yousef Mohamed and Saja Elsayed, Samsung Innovation Campus.

## License

MIT for the code. The dataset keeps its own license on Kaggle.
