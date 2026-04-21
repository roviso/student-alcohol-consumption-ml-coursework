The dataset collects survey responses from 1,044 secondary school students in Portugal, covering their social life, family background, academic performance, and alcohol use.
Key columns to know:

G1, G2, G3 — first, second, and final period grades (0–20). G3 is the classic prediction target.
Dalc, Walc — workday and weekend alcohol consumption (1–5 scale)
studytime, failures, absences — academic behavior features
Medu, Fedu — parental education levels
famrel, goout, freetime — lifestyle/social features
Mix of binary (yes/no), categorical (job, reason), and numeric features

Now here's a visual map of all the ML tasks to be build from the student_alcohol_ml_task_map.svg:


summary:
Top ML tasks to do:
Regression — Predict the final grade G3 using all the social, family, and study features. This is the most popular use case for this dataset. Use Linear Regression as a baseline, then try Random Forest.
Binary classification — Binarize G3 into pass (≥10) / fail (<10) and train a classifier. Great for practicing Logistic Regression, SVM, or KNN.
Multi-class classification — Predict alcohol consumption level (Dalc or Walc, values 1–5). A more unique angle that fits the dataset's name.
Clustering (unsupervised) — Use K-means to find natural student groupings based on their lifestyle and academic features — no labels needed.
Feature importance analysis — Use a Random Forest or correlation matrix to find out which features (studytime, failures, goout, etc.) matter most for predicting grades.
Preprocessing I'll need to handle:

Encode categoricals like Mjob, Fjob, reason, guardian (one-hot or label encoding)
Scale numeric features like age, absences, studytime (standardization or min-max — I've covered this!)
Watch out for outliers in absences — one student has 75 absences!
Train/test split + cross-validation for evaluation

For an assignment, a solid structure would be: EDA → preprocessing → baseline regression/classification → try 2–3 algorithms → compare with metrics (RMSE for regression, accuracy/F1 for classification).
Want me to write starter code for any of these tasks?