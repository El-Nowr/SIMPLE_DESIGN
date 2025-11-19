import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing


class ResourcePoolingGNN(MessagePassing):
    def __init__(self, hidden_dim=64, num_iterations=10):
        super(ResourcePoolingGNN, self).__init__(aggr='add')
        self.num_iterations = num_iterations
#U_i= lg(S-i)- c_i*b_i
        # CHANGE THIS - Node encoder now takes 1 feature instead of 2
        # OLD: nn.Linear(2, hidden_dim)
        self.node_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim),  # Changed from 2 to 1
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # Message network (unchanged)
        self.message_nn = nn.Sequential(
            nn.Linear(hidden_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # Update network (unchanged)
        self.update_nn = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # CHANGE THIS - Effort predictor now takes hidden_dim + 1 features
        # OLD: nn.Linear(hidden_dim + 2, hidden_dim)
        self.effort_predictor = nn.Sequential(
            nn.Linear(hidden_dim + 1, hidden_dim),  # Changed from +2 to +1
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    def forward(self, x, edge_index, edge_attr):
        # Initial node embeddings
        h = self.node_encoder(x)

        # Iterative message passing
        for _ in range(self.num_iterations):
            h = self.propagate(edge_index, x=h, edge_attr=edge_attr)

        # Final prediction with skip connection to input
        final_features = torch.cat([h, x], dim=-1)
        return self.effort_predictor(final_features)

    def message(self, x_j, edge_attr):
        # Simple message function
        message_input = torch.cat([x_j, edge_attr], dim=1)
        return self.message_nn(message_input)

    def update(self, aggr_out, x):
        # Update node embeddings
        inputs = torch.cat([x, aggr_out], dim=1)
        return self.update_nn(inputs)