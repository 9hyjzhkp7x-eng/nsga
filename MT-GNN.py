import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import NNConv, global_max_pool, BatchNorm
from torch_geometric.data import Data
from torch_geometric.nn import NNConv, global_mean_pool

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # 使用GPU或CPU

class MT_GNN(nn.Module):
    def __init__(self, num_node_features, num_edge_features, num_output_features_dis, num_output_features_in):
        super(MT_GNN, self).__init__()

        # Edge encoder
        self.edge_encoder = nn.Sequential(
            nn.Linear(num_edge_features, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 64)
        )

        # Edge MLP for NNConv
        self.edge_mlp1 = nn.Sequential(
            nn.Linear(64, num_node_features * 64)
        )

        self.edge_mlp2 = nn.Sequential(
            nn.Linear(64, 64 * 128)
        )

        self.edge_mlp3 = nn.Sequential(
            nn.Linear(64, 128 * 256)
        )

        self.edge_mlp4 = nn.Sequential(
            nn.Linear(64, 256 * 128)
        )

        self.edge_mlp5 = nn.Sequential(
            nn.Linear(64, 128 * 64)
        )

        self.edge_mlp6 = nn.Sequential(
            nn.Linear(64, 64 * 64)
        )

        self.conv1 = NNConv(num_node_features, 64, self.edge_mlp1, aggr='mean')
        self.conv2 = NNConv(64, 128, self.edge_mlp2, aggr='mean')
        self.conv3 = NNConv(128, 256, self.edge_mlp3, aggr='mean')
        self.conv4 = NNConv(256, 128, self.edge_mlp4, aggr='mean')
        self.conv5 = NNConv(128, 64, self.edge_mlp5, aggr='mean')
        self.conv6 = NNConv(64, 64, self.edge_mlp6, aggr='mean')

        self.fc1 = nn.Linear(64, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 16)
        #self.fc4 = nn.Linear(16, 14)

        self.fc_dis = nn.Linear(16, num_output_features_dis)
        self.fc_in = nn.Linear(16, num_output_features_in)


        self.dropout = nn.Dropout(0.5)

    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x.to(device), data.edge_index.to(device), data.edge_attr.to(
            device), data.batch.to(device)

        # Encode edge attributes
        edge_attr = self.edge_encoder(edge_attr)

        x = F.relu(self.conv1(x, edge_index, edge_attr))
        #print(f"x after conv1: {x}")
        x = F.relu(self.conv2(x, edge_index, edge_attr))
        x = F.relu(self.conv3(x, edge_index, edge_attr))
        x = F.relu(self.conv4(x, edge_index, edge_attr))
        x = F.relu(self.conv5(x, edge_index, edge_attr))
        x = F.relu(self.conv6(x, edge_index, edge_attr))

        x = global_mean_pool(x, batch)

        x1 = F.relu(self.fc1(x))
        x1 = F.relu(self.fc2(x1))
        x1 = F.relu(self.fc3(x1))
        #x1 = F.relu(self.fc4(x1))

        x2 = F.relu(self.fc1(x))
        x2 = F.relu(self.fc2(x2))
        x2 = F.relu(self.fc3(x2))

        # Separate outputs
        dis_output = self.fc_dis(x1)
        in_output = self.fc_in(x2)

        return dis_output, in_output
