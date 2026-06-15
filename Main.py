import time
import torch
torch.cuda.empty_cache()
import os
from torch_geometric.data import DataLoader
from Utils_Pooling import Net3
torch.manual_seed(7)
os.makedirs('checkpoints', exist_ok=True)
import MyFileOperator
import numpy as np
from sklearn.neighbors import NearestNeighbors
from scipy.spatial import cKDTree

DATASET_NAME = 'Tobermory'
BATCH_SIZE = 20  # 100
HIDDEN_DIM = 32
EPOCHS = 200  # 200
LEARNING_RATE = 1e-2
WEIGHT_DECAY = 1e-5
SCHEDULER_PATIENCE = 10
SCHEDULER_FACTOR = 0.1
EARLY_STOPPING_PATIENCE = 50

path_r = '../0Data/'
print('-----------------------------------------------------read train set------------------------------------------------------')
train_data = MyFileOperator.read_file_7(path_r+'Data_train.txt')
train_neighbors_id = MyFileOperator.read_file_2(path_r+'train_Neighbors_Index.txt')
train_neighbors_edge = MyFileOperator.read_file_3(path_r+'train_Neighbors_Edge.txt')
train_y = MyFileOperator.read_file_2(path_r+'train_y.txt')
train_y = torch.tensor(train_y, dtype=torch.int64)
train_loader = DataLoader(train_y, batch_size=BATCH_SIZE, shuffle=True)

# print('-----------------------------------------------------read test set------------------------------------------------------')
# test_data = MyFileOperator.read_file_7(path_r+'Data_test.txt')
# test_neighbors_id = MyFileOperator.read_file_2(path_r+'test_Neighbors_Index_100.txt')
# test_neighbors_edge = MyFileOperator.read_file_3(path_r+'test_Neighbors_Edge_100.txt')
# test_y = MyFileOperator.read_file_2(path_r+'test_y.txt')
# test_y = torch.tensor(test_y, dtype=torch.int64)
# test_loader = DataLoader(test_y, batch_size=BATCH_SIZE, shuffle=True)

# device = torch.device('gpu')
if torch.cuda.is_available():
    device = "cuda:0"
    print('using GPU')
else:
    device = "cpu"
    print('using CPU')
device = torch.device(device)

# Model, Optimizer and Loss definitions
input_dim = 6
NUM_class = 8
model = Net3(input_dim=input_dim, hidden_dim=HIDDEN_DIM, num_classes=NUM_class).to(device)
a = model.parameters()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer=optimizer,
                                                       patience=SCHEDULER_PATIENCE,
                                                       factor=SCHEDULER_FACTOR,
                                                       verbose=True)
nll_loss = torch.nn.NLLLoss()

best_val_loss = float('inf')
best_test_acc = 0
wait = None
for epoch in range(EPOCHS):
    print('------------------------------------epoch: '+str(epoch)+'-----------------------------------------------')
    # Training the model
    s_time = time.time()
    train_loss = 0.
    train_corrects = 0
    model.train()
    for i, data in enumerate(train_loader):
        print('------------------epoch: '+str(epoch)+'---------------train_loader: ' + str(i))
        s = time.time()
        data = data.to(device)
        optimizer.zero_grad()  # 将梯度归零, 对每个batch调用一遍zero_grad()将参数梯度置0
        y = data
        x = []
        neighbor_total = 0
        for n in range(len(y)):
            id = int(y[n, 0].item())
            neighbors_id = train_neighbors_id[np.where(train_neighbors_id[:, 0] == id)]
            neighbors_edge = train_neighbors_edge[np.where(train_neighbors_edge[:, 0] == id)]
            if n == 0:
                x = train_data[neighbors_id[:, 1], :]
                edge_index = neighbors_edge[:, 1:3]
                batch = torch.ones(len(neighbors_id), dtype=torch.int64) * n
                neighbor_total = neighbor_total + len(neighbors_id)
            else:
                x = np.vstack((x, train_data[neighbors_id[:, 1], :]))
                edge_index = np.vstack((edge_index, neighbors_edge[:, 1:3]+neighbor_total))
                neighbor_total = neighbor_total + len(neighbors_id)
                batch = torch.cat((batch, torch.ones(len(neighbors_id), dtype=torch.int64) * n), 0)
        # data.x用于存储每个节点的特征, 形状是[num_nodes, num_node_features]
        # edge_index: 用于存储节点之间的边, 形状是 [2, num_edges]
        # batch: 存储每个节点属于哪个batch里, [num_nodes,]
        # out, loss_pool = model(data.x, data.edge_index, data.batch)
        x = torch.tensor(x[:, 1:7], dtype=torch.float32)
        x = x.to(device)
        edge_index = torch.tensor(edge_index.T, dtype=torch.int64)
        edge_index = edge_index.to(device)
        batch = batch.to(device)
        out, loss_pool = model(x, edge_index, batch)
        loss_classification = nll_loss(out, y[:, 1].view(-1))
        loss = loss_classification + 0.01 * loss_pool

        loss.backward()  # 将损失loss 向输入侧进行反向传播;反向传播计算得到每个参数的梯度值
        train_loss += loss.item()
        train_corrects += out.max(dim=1)[1].eq(y[:, 1].view(-1)).sum().item()
        optimizer.step()  # 通过梯度下降执行一步参数更新
        # print(f'{i}/{len(train_loader)}, {time.time() - s}')

    train_loss /= len(train_loader)
    train_acc = train_corrects / len(train_y)
    print('----------------train accuracy: '+str(train_acc)+'------------------')
    scheduler.step(train_loss)  # 对lr进行调整

    # Test
    test_loss = 0.
    test_corrects = 0
    model.eval()
    with torch.no_grad():
        for i, data in enumerate(test_loader):
            print('------------------epoch: '+str(epoch)+'---------------test_loader: ' + str(i))
            s = time.time()
            data = data.to(device)
            y = data
            x = []
            neighbor_total = 0
            for n in range(len(y)):
                id = int(y[n, 0].item())
                neighbors_id = test_neighbors_id[np.where(test_neighbors_id[:, 0] == id)]
                neighbors_edge = test_neighbors_edge[np.where(test_neighbors_edge[:, 0] == id)]
                if n == 0:
                    x = test_data[neighbors_id[:, 1], :]
                    edge_index = neighbors_edge[:, 1:3]
                    batch = torch.ones(len(neighbors_id), dtype=torch.int64) * n
                    neighbor_total = neighbor_total + len(neighbors_id)
                else:
                    x = np.vstack((x, test_data[neighbors_id[:, 1], :]))
                    edge_index = np.vstack((edge_index, neighbors_edge[:, 1:3] + neighbor_total))
                    neighbor_total = neighbor_total + len(neighbors_id)
                    batch = torch.cat((batch, torch.ones(len(neighbors_id), dtype=torch.int64) * n), 0)
            x = torch.tensor(x[:, 1:7], dtype=torch.float32)
            x = x.to(device)
            edge_index = torch.tensor(edge_index.T, dtype=torch.int64)
            edge_index = edge_index.to(device)
            batch = batch.to(device)
            out, loss_pool = model(x, edge_index, batch)
            loss_classification = nll_loss(out, y[:, 1].view(-1))
            loss = loss_classification + 0.01 * loss_pool
            test_loss += loss.item()
            test_corrects += out.max(dim=1)[1].eq(y[:, 1].view(-1)).sum().item()
            pred = out.max(dim=1)[1]
            pred = torch.cat((y[:, 0].unsqueeze(0), pred.unsqueeze(0)), 0)
            if i == 0:
                pred_all = pred
            else:
                pred_all = torch.cat((pred_all, pred), 1)

    test_loss /= len(test_loader)
    test_acc = test_corrects / len(test_y)
    print('---------------------test accuracy: ' + str(test_acc)+'------------------------')

pred_all = pred_all.cpu().numpy().T
pred_all = pred_all[pred_all[:, 0].argsort()]
data_pred = np.hstack((test_y.numpy(), pred_all[:, 1].reshape(-1, 1)))
MyFileOperator.write_3(path_r + 'test_y_pred.txt', data_pred)
