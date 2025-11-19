import numpy as np
import torch
from torch_geometric.data import Data, Dataset
from tqdm import tqdm
from BestResponse import BR_dynamics  
def generate_game_new(n=20):
    """Generate random game using BR_dynamics as ground truth"""
   # if seed is not None:
     #   np.random.seed(seed)
    
    # Generate adjacency matrix with more reasonable parameters
    A = np.random.binomial(1, 0.4, size=(n, n))  
    A = (A + A.T) / 2  # Make symmetric
    A = (A > 0).astype(float)
    A = A * 0.1 + 0.05  # Scale edges to 0.1-0.4 range
    np.fill_diagonal(A, 1.0)  # Self-benefit = 1.0
    #print("Adj Matrix:" , A)
    # REMOVE THIS LINE: L = np.random.uniform(1, 10, size=n)
    
    # Higher costs to keep efforts reasonable
    c = np.random.uniform(0.5, 1.5, size=n)
    
    # Use BR_dynamics for ground truth
    X = torch.tensor(A, dtype=torch.float)
    c_torch = torch.tensor(c, dtype=torch.float).unsqueeze(-1)
    equilibrium = BR_dynamics(X, c_torch)
    
    # CHANGE THIS LINE - Only use c, not L
    # OLD: node_features = torch.tensor(np.column_stack([L, c]), dtype=torch.float)
    node_features = torch.tensor(c.reshape(-1, 1), dtype=torch.float)  # Shape: [n, 1]
    
    #edge_index = torch.tensor(np.vstack(np.nonzero(A)), dtype=torch.long)
    #edge_attr = torch.ones((edge_index.shape[1], 1), dtype=torch.float)
    #edge_attr = torch.tensor(A[edge_index[0], edge_index[1]],dtype=torch.float).reshape(-1,1)
    # Find all non-zero edges (i -> j)
    rows, cols = np.nonzero(A)                     # arrays of length E

# Build edge_index from (row, col) pairs
    edge_index = torch.tensor(
        np.vstack([rows, cols]),
        dtype=torch.long
    )

# Use the actual adjacency weights A_ij as edge attributes
    edge_weights = A[rows, cols].astype(np.float32)  # shape: [E]
    edge_attr = torch.tensor(edge_weights, dtype=torch.float).view(-1, 1)
    #print("Sample edge_attr:", edge_attr[:10].view(-1))
    #print("Unique values:", torch.unique(edge_attr)[:10])


    data = Data(x=node_features, edge_index=edge_index, edge_attr=edge_attr)
    
    # CHANGE THIS LINE - Remove L from return
    # OLD: return {'n': n, 'A': A, 'L': L, 'c': c, 'E': equilibrium.squeeze().numpy(), 'data': data}
    #print(edge_attr.shape, edge_index.shape)
    return {'n': n, 'A': A, 'c': c, 'E': equilibrium.squeeze().numpy(), 'data': data}
def generate_game_dataset_new(num_samples, agent_count):
    """Generate dataset of games"""
    dataset = []
    for i in tqdm(range(num_samples)):
        game = generate_game_new(n=agent_count)
        dataset.append(game)
    return dataset

class RPIDSDatasetNew(Dataset):
    """Dataset wrapper"""
    def __init__(self, games):
        super().__init__()
        self.games = games
    
    def len(self):
        return len(self.games)
    
    def get(self, idx):
        game = self.games[idx]
        data = game['data'].clone()
        data.y = torch.tensor(game['E'], dtype=torch.float).view(-1, 1)
        return data

