
import pickle
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import numpy as np
from sklearn.model_selection import train_test_split
import sklearn
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import os

import time
import psutil
from memory_profiler import memory_usage
process = psutil.Process(os.getpid())

# --- Start measuring ---
start_time = time.time()
start_cpu_time = time.process_time()
mem_usage_before = memory_usage()[0]  # initial memory
cpu_before = process.cpu_percent(interval=None)


plt.rcParams.update({'font.size': 14}) 
# Load the dataset


df1=pd.read_csv("Experiments_new/22_08/df1_alpha.csv")

#df1=pd.read_csv("normal_dataset_correct.csv")

#df1=pd.read_csv("Experiments_new/01_09/df2_mu_0_25.csv")#smooth
#df1=pd.read_csv("Experiments_new/01_09/df2_mu_1.csv") #moderate, done
#df1=pd.read_csv("Experiments_new/01_09/df2_mu_5.csv") #abrupt #done


#contamination
#alpha =0.009
#mu025= 0.005
#mu1 =0.0046
#mu5 = 0.0046

# Set the window size and accuracy threshold
window_size = 1000
accuracy_threshold = 0.98
f1_threshold = 0.9
precision_threshold = 0.8
recall_threshold = 0.8
auc_threshold=0.1
model_colors = ['blue', 'red', 'green', 'orange', 'purple']



# Lists to store accuracy, precision, recall, and f1-score values, and window indices for each model
acc_lists = [[]]  # Initialize with an empty list for the initial model
precision_lists = [[]]
recall_lists = [[]]
f1_lists = [[]]
auc_lists=[[]]
window_indices_list = [[]]  # Initialize with an empty list for the initial model
ind_trigger = []

# Load the initial model
pipeline1 = pickle.load(open('iforest.pkl', 'rb'))
models = [pipeline1]
retraining_indices = []
# Track the current model index
model_index = 0
predictions_list = []

# Initialize the starting index
i = 0
max_iteration = 10
num_retraining_windows = 0
no_prediction_mask = np.ones(len(df1), dtype=bool)
actual_data_index_list = []  # Initialize a list to store the actual data index for each window
new_window_size = window_size 

preprocessor = ColumnTransformer(transformers=
                                 [

                                  ("scaler", StandardScaler(), [0])])
#contamination=0.0042:5/9
model=IsolationForest(contamination=0.0046)

iforest = Pipeline(steps=[('preprocessor', preprocessor),('model',model)])

while i < len(df1) - 1:
    print('actual i', i)

    # Select the current window of data
    window_df = df1.iloc[i: i + window_size]
    Diff = window_df[['Diff']]
    ttrue = df1['Event'].iloc[i: i + window_size]

    # Make predictions using the current model
    predictions = models[model_index].predict(Diff)
    predictions_list.append(pd.DataFrame(predictions, columns=['predictions']))

    # Calculate accuracy, precision, recall, and f1-score
    accuracy = accuracy_score(ttrue, predictions)
    precision = precision_score(ttrue, predictions, average=None)[0]
    recall = recall_score(ttrue, predictions, average=None)[0]
    f1 = f1_score(ttrue, predictions)
    fpr, tpr, _ = roc_curve(ttrue, predictions)
    roc_auc = auc(fpr, tpr)
    print("AUC-ROC before retraining loop:", roc_auc)
    print('f1 before retraining loop:', f1)
    # Append accuracy, precision, recall, and f1-score to the current model's lists
    if len(acc_lists) <= model_index:
        acc_lists.append([])
    if len(precision_lists) <= model_index:
        precision_lists.append([])
    if len(recall_lists) <= model_index:
        recall_lists.append([])
    if len(f1_lists) <= model_index:
        f1_lists.append([])
    if len(auc_lists)<=model_index:
        auc_lists.append([])

    acc_lists[model_index].append(accuracy)
    precision_lists[model_index].append(precision)
    recall_lists[model_index].append(recall)
    f1_lists[model_index].append(f1)
    auc_lists[model_index].append(roc_auc)
    # Append window index to the window indices list
    if len(window_indices_list) <= model_index:
        window_indices_list.append([])

    window_indices_list[model_index].append(i)

    no_prediction_mask[i: i + window_size] = True
    
    # Check if accuracy is below threshold
    if accuracy < accuracy_threshold:
    #if precision < precision_threshold:
        print("Alert!")
        print('Alert !', i)
        # Check if a new model needs to be trained
        if i >= window_size:
            # Define the retraining and retesting data
            X = df1[['Diff']].iloc[i: i + window_size]
            y = df1[['Event']].iloc[i: i + window_size]
            retraining_data_x, retesting_data_x, retraining_data_y, retesting_data_y = sklearn.model_selection.train_test_split(X, y, test_size=0.3, random_state=21)
            print('retraining window:', i, i + window_size)
            print('len retraining w', len(retraining_data_x))
            print('len retesting w', len(retesting_data_x))
            if len(retraining_data_x) > 0 and len(retesting_data_x) > 0:
                # Train a new model
                print('Triggered training')
                new_model = iforest.fit(retraining_data_x)
                pred = new_model.predict(retesting_data_x)
                no_prediction_mask[i : i + window_size ] = False
                acc_train = accuracy_score(retesting_data_y, pred)
                f1_train = f1_score(retesting_data_y, pred)
                prec_train = precision_score(retesting_data_y, pred, average=None)[0]
                rec_train = recall_score(retesting_data_y, pred,average=None)[0]
                
                fpr, tpr, _ = roc_curve(retesting_data_y, pred)
                roc_auc = auc(fpr, tpr)
                print("AUC-ROC train:", roc_auc)
                # Increment the model index
                model_index += 1
                print('acc train:', acc_train)
                print('f1_train :', f1_train)
                # Append the new model to the models list
                models.append(new_model)
                
                retraining_indices.extend(range(i, i + new_window_size))

                # Incrementally increase the window size until accuracy_threshold is reached
                for iteration in range(1, max_iteration + 1):
                    print('iteration', iteration)
                    num_retraining_windows=0
                    if acc_train >= accuracy_threshold or iteration== max_iteration:
          
                        i = i + new_window_size
                        print('break')
                        break  # Break the loop if the desired accuracy is achieved
                    else:
                        # Increase the retraining window size
                        new_window_size = window_size * (iteration + 1)
                        print('new_window_size', new_window_size)
                        # Reset retraining data
                        X = df1[['Diff']].iloc[i: i + new_window_size]
                        y = df1[['Event']].iloc[i: i + new_window_size]
                        retraining_data_x, retesting_data_x, retraining_data_y, retesting_data_y = sklearn.model_selection.train_test_split(X, y, test_size=0.3, random_state=21)
                        
                        print('retraining w:', i,  i + new_window_size)
                        print('len retraining w', len(retraining_data_x))
                        print('len retesting w', len(retesting_data_x))
                        retraining_indices.extend(range(i, i + new_window_size))
                        if len(retraining_data_x) > 0 and len(retesting_data_x) > 0:
                            # Retrain the model with the new window size
                            new_model = iforest.fit(retraining_data_x)
                            pred = new_model.predict(retesting_data_x)
                            acc_train = accuracy_score(retesting_data_y, pred)
                            f1_train = f1_score(retesting_data_y, pred)
                            prec_train = precision_score(retesting_data_y, pred,average=None)[0]
                            rec_train = recall_score(retesting_data_y, pred, average=None)[0]
                            fpr, tpr, _ = roc_curve(retesting_data_y, pred)
                            roc_auc = auc(fpr, tpr)
                            print(" new AUC-ROC train :", roc_auc)
                            print('new_acc_train:', acc_train)
                            print('new f1 train:', f1_train)
                            num_retraining_windows += 1
                            print('num_retraining_windows:', num_retraining_windows)
                            # Update the index to skip the retesting window
                            print('new i end else', i)

                        else:
                            print('insufficient data for retraining for i ', i)
                            break
            else:
                print('insufficient data for i', i )
    else:
        if num_retraining_windows > 0:
            i = i + new_window_size  # Update i based on retraining
            print('i if retraining:', i)
        else:
            i = i + window_size 
            print('i without retraining:',i)# Update i normally"""
    
#with retraining 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# First figure
predictions_df = pd.concat(predictions_list, ignore_index=True)
common_rows = df1.index.intersection(predictions_df.index)
true_labels = df1.loc[common_rows, 'Event']
predictions = predictions_df.loc[common_rows, 'predictions']
Diff = df1.loc[common_rows, 'Diff']

tn_indices = np.where((true_labels == 1) & (predictions == 1))[0]
tp_indices = np.where((true_labels == -1) & (predictions == -1))[0]
fp_indices = np.where((true_labels == 1) & (predictions == -1))[0]
fn_indices = np.where((true_labels == -1) & (predictions == 1))[0]

tn_values = df1.iloc[tn_indices]['Diff'].values
tp_values = df1.iloc[tp_indices]['Diff'].values
fp_values = df1.iloc[fp_indices]['Diff'].values
fn_values = df1.iloc[fn_indices]['Diff'].values

valid_retraining_indices = []

# Check if the indices are within the valid range of the DataFrame
for index in retraining_indices:
    if index >= 0 and index < len(df1):
        valid_retraining_indices.append(index)
        
fig, axes = plt.subplots(1, 2, figsize=(18, 6))  # Create a 1x2 grid for the subplots

# Plotting the first figure
axes[0].scatter(fn_indices, fn_values, c='orange', label='FN', s=5)
axes[0].scatter(tn_indices, tn_values, c='green', label='TN', s=5)
axes[0].scatter(fp_indices, fp_values, c='blue', label='FP', s=5)
axes[0].scatter(tp_indices, tp_values, c='red', label='TP', s=5)
axes[0].scatter(valid_retraining_indices, df1.loc[valid_retraining_indices, 'Diff'], c='gray', label='Retraining', s=8)

axes[0].set_xlabel('Observations')
axes[0].set_ylabel('Residual(s)')
axes[0].legend()
axes[0].set_title('IForest-based approach on Dataset 2.3 with retraining')

# Plotting the second figure
plt.sca(axes[1])  # Set the current axis to the second subplot
for model_idx, acc_vals in enumerate(acc_lists):
    color = model_colors[model_idx % len(model_colors)]
    window_indices_model = window_indices_list[model_idx]
    if len(window_indices_model) > 0 and len(acc_vals) > 0:
        plt.plot(window_indices_model, acc_vals, marker='o', linestyle='-', label=f'Model {model_idx+1}', color=color)

plt.legend()
plt.axhline(y=accuracy_threshold, color='r', linestyle='-')
plt.xlabel('Observations')
plt.ylabel('Accuracy')
plt.title(f'Accuracy for each Sliding Window (Window Size: {window_size})')
#plt.ylim(0.95, 1.00)
# Adjust layout and save the figure
plt.tight_layout()
plt.savefig('new_figures/Combined_subplots_dataset23_witcpuh_retraining.svg') 
plt.savefig('new_figures/Combined_subplots_dataset23_with_retraining.png', transparent=True) 
plt.show()  # Show the figure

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
print(f"CPU Time: {cpu_time:.4f} seconds")
print(f"Approx. Memory Usage: {peak_memory:.2f} MB")
print(f"CPU Usage: {cpu_percent:.2f} %")