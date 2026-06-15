import time
import torch
torch.cuda.empty_cache()
import os
from torch_geometric.datasets import TUDataset
from torch_geometric.data import DataLoader
from Utils_Pooling import Net3
torch.manual_seed(7)
os.makedirs('checkpoints', exist_ok=True)
import MyFileOperator
import numpy as np
from sklearn.neighbors import NearestNeighbors
from scipy.spatial import cKDTree

# DATASET_NAME_train = 'train'
DATASET_NAME_test = 'test'
BATCH_SIZE = 100  # 100
HIDDEN_DIM = 32
EPOCHS = 100  # 200
LEARNING_RATE = 1e-2
WEIGHT_DECAY = 1e-5
SCHEDULER_PATIENCE = 10
SCHEDULER_FACTOR = 0.1
EARLY_STOPPING_PATIENCE = 50

path_r = '../0Data/AblationStudy/Neighbor/'
# print('-----------------------------------------------------read train set------------------------------------------------------')
# dataset_train = TUDataset(path_r, name=DATASET_NAME_train, use_node_attr=True, use_edge_attr=True)
# train_loader = DataLoader(dataset_train, batch_size=BATCH_SIZE, shuffle=True)

print('-----------------------------------------------------read test set------------------------------------------------------')
dataset_test = TUDataset(path_r, name=DATASET_NAME_test, use_node_attr=True, use_edge_attr=True)
test_loader = DataLoader(dataset_test, batch_size=BATCH_SIZE, shuffle=True)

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
    print('******************************************epoch: '+str(epoch)+'******************************************')
    # Training the model
    s_time = time.time()
    train_loss = 0.
    train_corrects = 0
    model.train()
    for i, data in enumerate(test_loader):
        print('-----epoch: '+str(epoch)+'-----train_loader: ' + str(i))
        s = time.time()
        data = data.to(device)
        optimizer.zero_grad()  # 将梯度归零, 对每个batch调用一遍zero_grad()将参数梯度置0
        # x_np = data.x.numpy()
        # edge_index_np = data.edge_index.numpy()
        # batch_np = data.batch.numpy()
        # data.x用于存储每个节点的特征, 形状是[num_nodes, num_node_features]
        # edge_index: 用于存储节点之间的边, 形状是 [2, num_edges]
        # batch: 存储每个节点属于哪个batch里, [num_nodes,]
        out, loss_pool = model(data.x, data.edge_index, data.batch)
        loss_classification = nll_loss(out, data.y[:, 1].view(-1))
        loss = loss_classification + 0.01 * loss_pool

        loss.backward()  # 将损失loss 向输入侧进行反向传播;反向传播计算得到每个参数的梯度值
        train_loss += loss.item()
        train_corrects += out.max(dim=1)[1].eq(data.y[:, 1].view(-1)).sum().item()
        optimizer.step()  # 通过梯度下降执行一步参数更新
        # print(f'{i}/{len(train_loader)}, {time.time() - s}')

    train_loss /= len(test_loader)
    train_acc = train_corrects / len(test_loader)
    print('-----epoch: '+str(epoch)+'----------------------------------------------train accuracy: '+str(train_acc))
    scheduler.step(train_loss)  # 对lr进行调整

    # Test
    test_loss = 0.
    test_corrects = 0
    model.eval()
    with torch.no_grad():
        for i, data in enumerate(test_loader):
            print('-----epoch: '+str(epoch)+'-----test_loader: ' + str(i))
            s = time.time()
            data = data.to(device)
            out, loss_pool = model(data.x, data.edge_index, data.batch)
            loss_classification = nll_loss(out, data.y[:, 1].view(-1))
            loss = loss_classification + 0.01 * loss_pool
            test_loss += loss.item()
            test_corrects += out.max(dim=1)[1].eq(data.y[:, 1].view(-1)).sum().item()
            pred = out.max(dim=1)[1]
            pred = torch.cat((data.y[:, 0].unsqueeze(0), pred.unsqueeze(0)), 0)
            if i == 0:
                pred_all = pred
            else:
                pred_all = torch.cat((pred_all, pred), 1)

    test_loss /= len(test_loader)
    test_acc = test_corrects / len(dataset_test)
    print('-----epoch: '+str(epoch)+'----------------------------------------------test accuracy: ' + str(test_acc))

    pred_all = pred_all.cpu().numpy().T
    pred_all = pred_all[pred_all[:, 0].argsort()]
    # data_pred = np.hstack((dataset_test.numpy(), pred_all[:, 1].reshape(-1, 1)))
    neighborNum = 20
    MyFileOperator.write_2(path_r + 'test_y_pred_epoch_'+str(epoch)+'_'+str(neighborNum)+'.txt', pred_all)
