from river import metrics, preprocessing, stream, anomaly, compose

# Dataset parameters
params = {'converters': {'Diff': float, 'Event': int}}
dataset_path = 'Experiments_new/normal_dataset_correct_0.csv'
threshold = 0.7

# Hyperparameter search space
n_trees_values = [3]
height_values = [3]
window_size_values = [50 ]

results = []

# Grid search over hyperparameters
for n_trees in n_trees_values:
    for height in height_values:
        for window_size in window_size_values:
            X_y = stream.iter_csv(dataset_path, target='Event', **params)
            
            model = compose.Pipeline(
                preprocessing.MinMaxScaler(),
                anomaly.HalfSpaceTrees(n_trees=n_trees, height=height, window_size=window_size, seed=42)
            )

            auc_metric = metrics.ROCAUC()
            precision_metric = metrics.Precision()
            recall_metric = metrics.Recall()

            for x, y in X_y:
                score = model.score_one(x)
                model.learn_one(x)

                pred = 1 if score > threshold else 0

                auc_metric.update(y, score)
                precision_metric.update(y, pred)
                recall_metric.update(y, pred)

            metrics_scores = {
                'n_trees': n_trees,
                'height': height,
                'window_size': window_size,
                'auc': auc_metric.get(),
                'precision': precision_metric.get(),
                'recall': recall_metric.get()
            }
            results.append(metrics_scores)

            print(f"Hyperparameters: n_trees={n_trees}, height={height}, window_size={window_size}")
            print(f"ROC AUC: {metrics_scores['auc']:.4f}, Precision: {metrics_scores['precision']:.4f}, Recall: {metrics_scores['recall']:.4f}")
            print("----------------------")

# Select best hyperparameters based on ROC AUC
best_params = max(results, key=lambda x: x['auc'])
print("Best Hyperparameters:", best_params)
#%%

# Train final model on a new dataset
final_dataset = 'Experiments_new/df2_mu_1_0.csv'
X_y = stream.iter_csv(final_dataset, target='Event', **params)
final_model = compose.Pipeline(
    preprocessing.MinMaxScaler(),
    anomaly.HalfSpaceTrees(n_trees=best_params['n_trees'],
                           height=best_params['height'],
                           window_size=best_params['window_size'],
                           seed=42)
)

for x, y in X_y:
    final_model.learn_one(x)
#%%