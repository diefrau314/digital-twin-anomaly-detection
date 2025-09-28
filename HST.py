
from river import compose
from river import metrics
from river import preprocessing
import pandas as pd
from river import stream
from river import anomaly
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import gridspec

#%%
import os

import time
import psutil
from memory_profiler import memory_usage
process = psutil.Process(os.getpid())



#%%

params = {'converters': {'Diff': float, 'Event': int },}
#X_y = stream.iter_csv('Experiments_new/03_07/df3_all_0.csv', target='Event', **params)
X_y = stream.iter_csv('normal_dataset_correct_0.csv', target='Event', **params)
#X_y = stream.iter_csv('Experiments_new/02_08/df3_0_ok.csv', target='Event', **params)
#X_y = stream.iter_csv('Experiments_new/23_07/df1_alpha2_0.csv', target='Event', **params)

x, y = next(X_y)
n_trees=5
height=3
window_size=100
model = compose.Pipeline(
    preprocessing.MinMaxScaler(),
    anomaly.HalfSpaceTrees(    
        n_trees=n_trees,
        height=height,
        window_size=window_size,
        seed=42)
)

#%%   

for x, y in X_y:
    score = model.score_one(x)
    model.learn_one(x)
    print(x,y)

#%%   
#mu=0

#X_y = stream.iter_csv('Experiments_new/23_07/df2_su_0.csv', target='Event', **params)
#X_y = stream.iter_csv('Experiments_new/22_08/df3_beta_0.csv', target='Event', **params)
X_y = stream.iter_csv('Experiments_new/22_08/df1_alpha_0.csv', target='Event', **params)

#X_y = stream.iter_csv('Experiments_new/01_09/df2_mu_0_25_0.csv', target='Event', **params)
#X_y = stream.iter_csv('Experiments_new/01_09/df2_mu_1_0.csv', target='Event', **params)
#X_y = stream.iter_csv('Experiments_new/01_09/df2_mu_5_0.csv', target='Event', **params)
#X_y = stream.iter_csv('Experiments_new/01_09/df2_mu_10_0.csv', target='Event', **params)

#X_y = stream.iter_csv('normal_dataset_correct_0.csv', target='Event', **params)


x, y = next(X_y)
#x, y
#model.learn_one(x)
#%%

# --- Start measuring ---
start_time = time.time()
start_cpu_time = time.process_time()
mem_usage_before = memory_usage()[0]  # initial memory
cpu_before = process.cpu_percent(interval=None)


#%%
# --- Initialize metrics ---
auc_metric = metrics.ROCAUC()
acc_metric = metrics.Accuracy()
prec_metric = metrics.Precision()
rec_metric = metrics.Recall()
f1_metric = metrics.F1()

# --- Lists to store results ---
score_list = []
pred_list = []
obs_list = []
Event_list = []

acc_list = []
prec_list = []
rec_list = []
f1_list = []
auc_list = []

threshold = 0.7  # Anomaly detection threshold

# --- Streaming loop ---
for x, y in X_y:
    score = model.score_one(x)
    model.learn_one(x)
    
    
    pred = 1 if score > threshold else 0
    
    print(x,y)
    auc_metric.update(y, score)
    acc_metric.update(y, pred)
    prec_metric.update(y, pred)
    rec_metric.update(y, pred)
    f1_metric.update(y, pred)
    # Store metrics and values
    score_list.append(round(score, 3))
    pred_list.append(pred)
    obs_list.append(x.get('Diff'))
    Event_list.append(y)
    
    acc_list.append(acc_metric.get())
    prec_list.append(prec_metric.get())
    rec_list.append(rec_metric.get())
    f1_list.append(f1_metric.get())
    auc_list.append(auc_metric.get())
    

        
    print(f'Anomaly score for x={x}: {score:.3f} ')
#%%

# --- Overall KPIs after streaming ---
print("=== Overall KPIs ===")
print(f"Accuracy : {acc_metric.get():.4f}")
print(f"Precision: {prec_metric.get():.4f}")
print(f"Recall   : {rec_metric.get():.4f}")
print(f"F1-score : {f1_metric.get():.4f}")
print(f"AUC      : {auc_metric.get():.4f}")


#%%
# --- End measuring ---
end_time = time.time()
end_cpu_time = time.process_time()  
mem_usage_after = memory_usage()[0]  # memory after execution
cpu_after = process.cpu_percent(interval=None)

runtime = end_time - start_time
cpu_time = end_cpu_time - start_cpu_time
peak_memory = mem_usage_after - mem_usage_before
cpu_percent = cpu_after - cpu_before

print(f"Wall-clock Runtime: {runtime:.4f} seconds")
print(f"Approx. Memory Usage: {peak_memory:.2f} MB")
print(f"CPU Time: {cpu_time:.4f} seconds")
print(f"CPU Usage: {cpu_percent:.2f} %")



#%% TP/FP/TN/FN visualization
import matplotlib.pyplot as plt

# Convert lists to arrays
diff_values = np.array(obs_list)
true_labels = np.array(Event_list)
predictions = np.array(pred_list)
scores = np.array(score_list)

# Compute TP/FP/TN/FN indices
tp_indices = np.where((true_labels == 1) & (predictions == 1))[0]
tn_indices = np.where((true_labels == 0) & (predictions == 0))[0]
fp_indices = np.where((true_labels == 0) & (predictions == 1))[0]
fn_indices = np.where((true_labels == 1) & (predictions == 0))[0]

# Get corresponding values
tp_values = diff_values[tp_indices]
tn_values = diff_values[tn_indices]
fp_values = diff_values[fp_indices]
fn_values = diff_values[fn_indices]

# Compute thresholds for visualization (optional)
mean_diff = np.mean(diff_values)
std_diff = np.std(diff_values)
alpha = mean_diff + 3*std_diff
beta = mean_diff - 3*std_diff

# Plot
plt.rcParams.update({'font.size': 11})
plt.figure(figsize=(6,4))
plt.scatter(fn_indices, fn_values, c='orange', label='FN', s=5)
plt.scatter(tp_indices, tp_values, c='red', label='TP', s=5)
plt.scatter(tn_indices, tn_values, c='green', label='TN', s=5)
plt.scatter(fp_indices, fp_values, c='blue', label='FP', s=5)
# plt.axhline(y=alpha, color='green', linestyle='--', linewidth=1)
# plt.axhline(y=beta, color='red', linestyle='--', linewidth=1)
plt.xlabel('Observations')
plt.ylabel('Residual(s)')
plt.title('HST-based approach on Dataset 0')
plt.legend(loc='best')
plt.savefig('new_figures/Dataset0_HST.svg')
plt.savefig('new_figures/Dataset0_HST.png', transparent=True, dpi=1000)
plt.show()


#%% Rolling window aggregation
all_metrics_data = pd.DataFrame({
    'Accuracy': acc_list,
    'Precision': prec_list,
    'Recall': rec_list,
    'F1': f1_list,
    'AUC': auc_list
})

window_size_plot = 1000
num_samples = len(all_metrics_data)
window_indices = []

mean_accuracies, mean_precisions, mean_recalls, mean_f1s, mean_aucs = [], [], [], [], []

for start in range(0, num_samples, window_size_plot):
    end = min(start + window_size_plot, num_samples)
    window = all_metrics_data[start:end]
    
    mean_accuracies.append(window['Accuracy'].mean())
    mean_precisions.append(window['Precision'].mean())
    mean_recalls.append(window['Recall'].mean())
    mean_f1s.append(window['F1'].mean())
    mean_aucs.append(window['AUC'].mean())
    window_indices.append(start)

mean_all_metrics_data = pd.DataFrame({
    'Accuracy': mean_accuracies,
    'Precision': mean_precisions,
    'Recall': mean_recalls,
    'F1': mean_f1s,
    'AUC': mean_aucs
})

# Save metrics
os.makedirs("new_figures", exist_ok=True)
mean_all_metrics_data.to_excel("new_figures/mean_all_metrics_data_hst.xlsx", index=True)

#%% Plot metrics
plt.figure(figsize=(8, 5))
plt.plot(window_indices, mean_accuracies, label='Accuracy', marker='o')
plt.xlabel('Observations')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Mean Accuracy over Rolling Windows')
plt.savefig('new_figures/Accuracy_hst.svg')
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(window_indices, mean_precisions, label='Precision', marker='o')
plt.plot(window_indices, mean_recalls, label='Recall', marker='o')
plt.plot(window_indices, mean_f1s, label='F1', marker='o')
plt.xlabel('Observations')
plt.ylabel('Metrics')
plt.legend()
plt.title('Mean Metrics over Rolling Windows')
plt.savefig('new_figures/metrics_hst.svg')
plt.show()








