import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, roc_auc_score
)
from time import time
import pickle

#%% Helper function
def print_outlier_ratio(y):
    uniq, cnt = np.unique(y, return_counts=True)
    print("----- Target count values: ")
    for u, c in zip(uniq, cnt):
        print(f"------ {u} -> {c} occurrences")
    print(f"----- Outlier ratio: {np.min(cnt)/len(y):.5f}")

#%% Load and preprocess dataset
df = pd.read_csv("normal_dataset_correct.csv")
df = df.iloc[:30000]
df = df[(df['Diff'] <= 12) & (df['Diff'] >= -12)].reset_index(drop=True)

alpha, beta = 1.7, -1.5
df['Event'] = df['Diff'].apply(lambda x: -1 if x > alpha or x < beta else 1)
df.fillna(method='ffill', inplace=True)

X = df[['Diff']]
y = df['Event']

#%% Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=21
)

#%% Define preprocessing and model pipeline
preprocessor = ColumnTransformer(transformers=[("scaler", StandardScaler(), [0])])
model = IsolationForest(contamination=0.0013, bootstrap=False, random_state=1)

iforest = Pipeline(steps=[('preprocessor', preprocessor), ('model', model)])

#%% Train model
tstart = time()
iforest.fit(X_train)
fit_time = time() - tstart

#%% Predictions and scoring
tstart = time()
pred = iforest.predict(X_test)
scoring = -iforest.score_samples(X_test)
predict_time = time() - tstart

#%% Evaluation metrics
acc = accuracy_score(y_test, pred)
print(f"Accuracy: {acc:.4f}")
print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred))



#%% Plot ROC Curve
# Map y_test and predictions consistently for ROC/AUC
y_true = y_test['Event'].apply(lambda x: 1 if x == -1 else 0).values  # 1=anomaly, 0=normal
scores = -iforest.decision_function(X_test)  # invert score so higher = more anomalous

# ROC curve and AUC
fpr, tpr, thresholds = roc_curve(y_true, scores)
auc_score = roc_auc_score(y_true, scores)

print("ROC AUC:", auc_score)

# Plot
plt.figure(figsize=(8,5))
plt.plot(fpr, tpr, label=f'Isolation Forest (AUC={auc_score:.3f})')
plt.plot([0,1], [0,1], 'k--', label='Random')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Isolation Forest')
plt.legend()
plt.show()

#%% Confusion matrix metrics
tn, fp, fn, tp = confusion_matrix(X_test['true'], X_test['anomaly'], labels=[1, -1]).ravel()
accuracy = (tp + tn) / (tp + tn + fp + fn)
precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * (precision * recall) / (precision + recall)

print(f"TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}")
print(f"Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1 Score: {f1:.4f}")

#%% Save model
pickle.dump(iforest, open("iforest.pkl", "wb"))
print("Model saved as iforest.pkl")

#%% TP/FP/FN/TN scatter plot

true_labels = X_test['true'].values
predictions = X_test['anomaly'].values
diff_values = X_test['Diff'].values

# Identify indices
tn_indices = np.where((true_labels == 1) & (predictions == 1))[0]
tp_indices = np.where((true_labels == -1) & (predictions == -1))[0]
fp_indices = np.where((true_labels == 1) & (predictions == -1))[0]
fn_indices = np.where((true_labels == -1) & (predictions == 1))[0]

# Extract values for plotting
tn_values = diff_values[tn_indices]
tp_values = diff_values[tp_indices]
fp_values = diff_values[fp_indices]
fn_values = diff_values[fn_indices]

# Plot
plt.figure(figsize=(8, 5))
plt.scatter(tn_indices, tn_values, c='green', label='TN', s=5)
plt.scatter(tp_indices, tp_values, c='red', label='TP', s=5)
plt.scatter(fp_indices, fp_values, c='blue', label='FP', s=5)
plt.scatter(fn_indices, fn_values, c='orange', label='FN', s=5)

plt.xlabel('Observations')
plt.ylabel('Residual(s)')
plt.title('Isolation Forest: TP/FP/FN/TN')
plt.legend(loc='best')

# Save figures
plt.savefig('new_figures/IF_TP_FP_FN_TN.svg', transparent=True)
plt.savefig('new_figures/IF_TP_FP_FN_TN.png', transparent=True, dpi=1000)
plt.show()
#%%