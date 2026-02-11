import os
import numpy as np
from src.construction import ConstructionModel

# Define the dataset name
dataset_name = f"_synthetic_beta_n=100_seed=18_b"

# Define the model parameters
args = {
    'cluster_sizes': [10]*10, 'bins_num': 8, 'dim': 2, 'directed': False,
    'beta_s': [1., -1.], 'beta_r': [-0.1, 0.],
    'prior_lambda': 3e1,
    'prior_sigma_s': 1e-2, 'prior_sigma_r': 7.5e-2,
    'prior_B_x0_s': .08, 'prior_B_x0_r': 1e6,
    'prior_B_ls_s': 1e-6, 'prior_B_ls_r': 0.5e-1,
    'device': "cpu", 'verbose': True, 'seed': 18,
    'max_time': 1000, 'min_time_diff': 20,
}

cm = ConstructionModel(**args)

# Define the dataset folder path
dataset_folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.', 'datasets', dataset_name)

# If the dataset folder does not exist, create it
if not os.path.exists(dataset_folder):
    os.makedirs(dataset_folder)

# Generate Synthetic-β network
num_nodes = 100
num_bins = 8
cluster_size = 10
intra_cluster_prob = 0.8
inter_cluster_prob = 0.01

# Initialize adjacency matrix
adj_matrix = np.zeros((num_nodes, num_nodes))

# Divide timeline into bins and assign clusters
for bin_idx in range(num_bins):
    clusters = np.random.permutation(num_nodes).reshape(-1, cluster_size)
    for cluster in clusters:
        for i in range(cluster_size):
            for j in range(i + 1, cluster_size):
                if np.random.rand() < intra_cluster_prob:
                    adj_matrix[cluster[i], cluster[j]] = 1
                    adj_matrix[cluster[j], cluster[i]] = 1
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            if adj_matrix[i, j] == 0 and np.random.rand() < inter_cluster_prob:
                adj_matrix[i, j] = 1
                adj_matrix[j, i] = 1

# Save the generated dataset and model
cm.save_model(file_path=os.path.join(dataset_folder, f"{dataset_name}.model"))
cm.write_edges(file_path=os.path.join(dataset_folder, f"{dataset_name}.edges"))
cm.save_animation(file_path=os.path.join(dataset_folder, f"{dataset_name}.mp4"))
cm.write_info(file_path=os.path.join(dataset_folder, f"{dataset_name}.info"))
