

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats as st
import seaborn as sns
import matplotlib.pyplot as plt

import os

import time
import psutil
from memory_profiler import memory_usage
process = psutil.Process(os.getpid())




dataset = pd.read_csv("Experiments_new/normal_dataset_correct.csv")


print (dataset.head())
 
Diff = dataset['Diff']
ttrue=dataset['Event']


moyenne = np.mean(Diff)
# la fonction round est juste pour arrondir a deux nombre apres virgule
print ("Moyenne est : ", round(moyenne, 2))

mediane = np.median(Diff)
print ("La mediane  est : ", round(mediane, 2))

Q1 = round(np.percentile(Diff, 25))
print("Quartile Q1 vaut : ", Q1)

# On calcule le quantile 0,75 qui est le quartile Q3
Q3 = round(np.percentile(Diff, 75))
print("Quartile Q3 vaut : ", round(np.percentile(Diff, 75)))

variance = np.var(Diff)
print ("La variance  est : ", round(variance, 2))

ecartType = np.std(Diff)
print ("Le ecart type  est : ", round(ecartType, 2))

threshold1=moyenne+3*ecartType
threshold2=moyenne-3*ecartType
print('mu + 3sigma:',threshold1)
print('mu - 3sigma:',threshold2)


#plt.scatter(Diff.index, Diff.values, s=5)
plt.scatter(Diff[ttrue == -1].index, Diff[ttrue == -1].values, s=5, c='red', label='Anomaly')
plt.scatter(Diff[ttrue == 1].index, Diff[ttrue == 1].values, s=5, c='green', label='Normal')
plt.title("Dataset 0")
plt.legend()
#plt.ylim(-10, 11)
plt.ylabel('Residual')
plt.xlabel('Observations')

plt.show()


#%%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Read datasets
dataset1 = pd.read_csv('Experiments_new/df2_mu_0_25.csv')
dataset2 = pd.read_csv('Experiments_new/df2_mu_1.csv')
dataset3 = pd.read_csv('Experiments_new/df2_mu_5.csv')
dataset4=pd.read_csv("Experiments_new/df1_alpha.csv")

# Define thresholds
threshold1 = 1.778
threshold2 = -1.302
plt.rcParams.update({'font.size': 14}) 
# Create a function to process and plot the results for each dataset
def process_and_plot(dataset, title_suffix, ax):
    Diff = dataset['Diff']
    anomalies = []
    index = []
    normal = []
    ind = []
    for i in range(len(Diff)):
        if Diff[i] < threshold2 or Diff[i] > threshold1:
            anomalies.append(Diff[i])
            index.append(Diff.index[i])
        else:
            normal.append(Diff[i])
            ind.append(Diff.index[i])

    dataset['predicted'] = np.where(dataset.index.isin(index), -1, 1)

    ttrue = dataset['Event']
    predicted = dataset['predicted']

    tn_indices = np.where((ttrue == 1) & (predicted == 1))[0]
    tp_indices = np.where((ttrue == -1) & (predicted == -1))[0]
    fp_indices = np.where((ttrue == 1) & (predicted == -1))[0]
    fn_indices = np.where((ttrue == -1) & (predicted == 1))[0]

    tn_values = dataset.iloc[tn_indices]['Diff'].values
    tp_values = dataset.iloc[tp_indices]['Diff'].values
    fp_values = dataset.iloc[fp_indices]['Diff'].values
    fn_values = dataset.iloc[fn_indices]['Diff'].values

    ax.scatter(fn_indices, fn_values, c='orange', label='FN', s=5)
    ax.scatter(tn_indices, tn_values, c='green', label='TN', s=5)
    ax.scatter(fp_indices, fp_values, c='blue', label='FP', s=5)
    ax.scatter(tp_indices, tp_values, c='red', label='TP', s=5)
    ax.axhline(y=threshold1, color='grey', linewidth=1, linestyle='--')
    ax.axhline(y=threshold2, color='grey', linewidth=1, linestyle='--')

    ax.set_xlabel('Observations')
    ax.set_ylabel('Residual(s)')
    ax.legend()
    ax.set_ylim(-7.89,34.77)
    ax.set_title(f'Threshold-based approach on Dataset {title_suffix}')




#%%

# --- Start measuring ---
start_time = time.time()
start_cpu_time = time.process_time()
mem_usage_before = memory_usage()[0]  # initial memory
cpu_before = process.cpu_percent(interval=None)

#%%
# Create subplots
fig, axes = plt.subplots(1, 3, figsize=(21, 5))

# Process and plot results for each dataset
#process_and_plot(dataset1, '2.1', axes[0])
#process_and_plot(dataset2, '2.2', axes[1])
#process_and_plot(dataset3, '2.3', axes[2])
process_and_plot(dataset4, '1', axes[2])

plt.tight_layout()
#plt.savefig('new_figures/threshold_datasets_subplots.png', transparent=True, dpi=1000)
#plt.savefig('new_figures/threshold_datasets_subplots.svg', transparent=True)
plt.show()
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
#%%




