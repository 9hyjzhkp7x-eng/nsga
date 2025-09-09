import pickle
import torch
import numpy as np
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data

# 从文件中加载图数据
file_path = 'cable_bridge_graph_data.pkl'
with open(file_path, 'rb') as f:
    graph_data = pickle.load(f)

# 准备数据集
data_list = []
y_dis_list = []
y_in_list = []


for sample in graph_data:
    if 'edges' not in sample or 'nodes' not in sample:
        print("Sample structure mismatch:", sample.keys())
        continue  # 跳过没有必要字段的样本

    node_features = []
    node_targets_dis = []
    node_targets_in = []

    for node in range(1, 25):  # 处理前24个节点
        coords = node_coords[node]
        if node in sample['nodes']:
            disp = sample['nodes'][node]
            node_features.append(
                [coords[0], coords[1], node_dofs.get(node, [0, 0, 0])[0], node_dofs.get(node, [0, 0, 0])[1],
                 node_dofs.get(node, [0, 0, 0])[2]])
            node_targets_dis.append([disp['disp_x'] * 1000, disp['disp_y'] * 1000])
        else:
            node_features.append(
                [coords[0], coords[1], node_dofs.get(node, [0, 0, 0])[0], node_dofs.get(node, [0, 0, 0])[1],
                 node_dofs.get(node, [0, 0, 0])[2]])
            node_targets_dis.append([0, 0])

    for ele in range(1, 11):  # 假设主梁的元素编号为1到10
        start_node, end_node = element_nodes[ele - 1]
        found = False
        for edge in sample['edges']:
            if (edge[0] == start_node and edge[1] == end_node) or (edge[0] == end_node and edge[1] == start_node):
                forces = edge[2]
                My_I = forces['moment_zi']
                My_J = forces['moment_zj']
                moment_energy_1 = 0.5 * ((My_I ** 2 / (E1 * Iy1)) + (My_J ** 2 / (E1 * Iy1))) * length1
                node_targets_in.append([My_I, My_J])
                #node_targets_in.append([moment_energy_1])
                found = True
                break


    for ele in range(11, 16):  # 主塔的元素编号为11到15
        start_node, end_node = element_nodes[ele - 1]
        found = False
        for edge in sample['edges']:
            if (edge[0] == start_node and edge[1] == end_node) or (edge[0] == end_node and edge[1] == start_node):
                forces = edge[2]
                My_I = forces['moment_zi']
                My_J = forces['moment_zj']

                node_targets_in.append([My_I, My_J])
                found = True
                break
        if not found:
            node_targets_in.append([0, 0])  # 如果找不到，则将力矩设置为0

    edge_attr = []
    edge_index = []
    for edge in sample['edges']:
        if edge[0] <= 24 and edge[1] <= 24:
            edge_attr.append([edge[2]['E'], edge[2]['A'], edge[2]['Iy'], edge[2]['length'], edge[2]['tension'],
                              edge[2]['beam_load']])
            edge_index.append([edge[0] - 1, edge[1] - 1])

    data = Data(x=torch.tensor(node_features, dtype=torch.float),  # 节点特征包含坐标和自由度
                y_dis=torch.tensor(node_targets_dis, dtype=torch.float),  # 节点位移作为输出目标
                y_in=torch.tensor(node_targets_in, dtype=torch.float),  # 主梁弯矩能量作为输出目标
                edge_index=torch.tensor(edge_index, dtype=torch.long).t().contiguous(),  # 边索引
                edge_attr=torch.tensor(edge_attr, dtype=torch.float))  # 边特征
    data_list.append(data)
    y_dis_list.extend(node_targets_dis)
    y_in_list.extend(node_targets_in)