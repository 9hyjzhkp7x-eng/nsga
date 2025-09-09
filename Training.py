from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader
import torch.optim as optim

# 划分训练集和临时集（30% 用于验证集和测试集）
train_data, temp_data = train_test_split(data_list, test_size=0.3, random_state=42)

# 将临时集再划分为验证集和测试集（各占 15%）
val_data, test_data = train_test_split(temp_data, test_size=0.5, random_state=42)

# 创建数据加载器
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
val_loader = DataLoader(val_data, batch_size=32, shuffle=False)
test_loader = DataLoader(test_data, batch_size=32, shuffle=False)

model = MT_GNN(num_node_features, num_edge_features, num_output_features_dis, num_output_features_in).to(device)

# 使用加权损失函数和正则化
criterion = Loss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)


# 训练函数
def train(model, data_loader, optimizer, criterion):
    model.train()
    for data in data_loader:
        optimizer.zero_grad()

        dis_output, in_output = model(data)

        # 确保目标形状与输出匹配
        dis_target = data.y_dis.view(dis_output.shape).to(device)
        in_target = data.y_in.view(in_output.shape).to(device)

        total_loss, loss_dis, loss_in = criterion(dis_output, in_output, dis_target, in_target)

        total_loss.backward()
        optimizer.step()

# 训练模型
model.train()
num_epochs = 200

train_losses_total = []
test_losses_total = []
train_losses_dis = []
test_losses_dis = []
train_losses_in = []
test_losses_in = []

for epoch in range(num_epochs):
    total_loss_dis = 0
    total_loss_in = 0
    total_loss_tower = 0
    total_loss_total = 0
    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        dis_output, in_output= model(batch)

        # 确保目标形状与输出匹配
        dis_target = batch.y_dis.view(dis_output.shape).to(device)
        in_target = batch.y_in.view(in_output.shape).to(device)

        total_loss, loss_dis, loss_in = criterion(dis_output, in_output, dis_target, in_target)
        total_loss.backward()
        optimizer.step()
        total_loss_dis += loss_dis.item() * len(batch)  # 乘以批次大小来获得总损失
        total_loss_in += loss_in.item() * len(batch)
        total_loss_total += total_loss.item() * len(batch)

    avg_loss_dis = total_loss_dis / len(train_loader.dataset)
    avg_loss_in = total_loss_in / len(train_loader.dataset)
    avg_loss_total = total_loss_total / len(train_loader.dataset)
    train_losses_dis.append(avg_loss_dis)
    train_losses_in.append(avg_loss_in)
    train_losses_total.append(avg_loss_total)

    # 在测试集上计算损失
    model.eval()
    test_loss_dis = 0
    test_loss_in = 0
    test_loss_tower = 0
    test_loss_total = 0
    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            dis_output, in_output = model(batch)
            dis_target = batch.y_dis.view(dis_output.shape).to(device)
            in_target = batch.y_in.view(in_output.shape).to(device)
            total_loss, loss_dis, loss_in = criterion(dis_output, in_output, dis_target, in_target)
            test_loss_dis += loss_dis.item() * len(batch)
            test_loss_in += loss_in.item() * len(batch)
            test_loss_total += total_loss.item() * len(batch)

    avg_test_loss_dis = test_loss_dis / len(test_loader.dataset)
    avg_test_loss_in = test_loss_in / len(test_loader.dataset)
    avg_test_loss_total = test_loss_total / len(test_loader.dataset)
    test_losses_dis.append(avg_test_loss_dis)
    test_losses_in.append(avg_test_loss_in)
    test_losses_total.append(avg_test_loss_total)

    print(f'Epoch [{epoch + 1}/{num_epochs}], '
          f'Train Loss (Displacement): {avg_loss_dis:.4f}, Test Loss (Displacement): {avg_test_loss_dis:.4f}, '
          f'Train Loss (Moment): {avg_loss_in:.4f}, Test Loss (Moment): {avg_test_loss_in:.4f}, '
          f'Train Total Loss: {avg_loss_total:.4f}, Test Total Loss: {avg_test_loss_total:.4f}')

print('训练完成')

model.eval()
with torch.no_grad():
    y_true_dis = []
    y_pred_dis = []
    y_true_in = []
    y_pred_in = []
    y_true_tower = []
    y_pred_tower = []

    for batch in test_loader:
        batch = batch.to(device)
        dis_output, in_output = model(batch)

        y_true_dis.extend(batch.y_dis.cpu().numpy())
        y_pred_dis.extend(dis_output.cpu().numpy())
        y_true_in.extend(batch.y_in.cpu().numpy())
        y_pred_in.extend(in_output.cpu().numpy())

# 转换为 numpy 数组
y_true_dis = np.array(y_true_dis).flatten()
y_pred_dis = np.array(y_pred_dis).flatten()
y_true_in = np.array(y_true_in).flatten()
y_pred_in = np.array(y_pred_in).flatten()
# 计算指标
mse_dis = mean_squared_error(y_true_dis, y_pred_dis)
mae_dis = mean_absolute_error(y_true_dis, y_pred_dis)
mse_in = mean_squared_error(y_true_in, y_pred_in)
mae_in = mean_absolute_error(y_true_in, y_pred_in)

print(f"before Mean Squared Error (Displacement): {mse_dis:.4f}")
print(f"before Mean Absolute Error (Displacement): {mae_dis:.4f}")
print(f"before Mean Squared Error (Moment Energy): {mse_in:.4f}")
print(f"before Mean Absolute Error (Moment Energy): {mae_in:.4f}")

# 计算 R2 分数
r2_dis = r2_score(y_true_dis, y_pred_dis)
r2_in = r2_score(y_true_in, y_pred_in)

print(f"before R^2 Score (Displacement): {r2_dis:.4f}")
print(f"before R^2 Score (Moment Energy): {r2_in:.4f}")
