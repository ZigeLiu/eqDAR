from platform import node
import torch
if torch.cuda.is_available:
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

from tseqdar.model.gotennet import GotenNet, out_state_rep
from tseqdar.model.egnn import EGNN
from tseqdar.model.E3NN import E3NN
from tseqdar.model.gat import GAT
from tseqdar.model.Schnet import SchNet

from tqdm import tqdm
import numpy as np
from tseqdar.utils.utils import train_step, test_step
from tseqdar.dataset import LaggedDataset
from tseadar.loss import VAMPloss, DisLoss
from torch_geometric.loader import DataLoader
import os, pickle, glob, pprint
from datetime import datetime

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--run_name", type=str, default="", help="Name of the run")
parser.add_argument("--model", type=str, default="gotennet", help="Model type: gotennet, egnn, e3nn, gat, schnet")
parser.add_argument("--lmax", type=int, default=2, help="Max order of spherical harmonics")
parser.add_argument("--out", type=int, default=4, help="Number of states")
parser.add_argument("--interact", type=int, default=3, help="Number of interaction blocks")
parser.add_argument("--head", type=int, default=4, help="Number of attention heads")
parser.add_argument("--node", type=int, default=16, help="Node feature dimension")

parser.add_argument("--data_dir", type=str, default="./data", help="Directory containing processed graph data")
parser.add_argument("--lag", type=int, default=2, help="Lag time for time-lagged pairs")
parser.add_argument("--rbf_cutoff", type=float, default=0.5, help="Cutoff distance for radial basis functions")

parser.add_argument("--output_dir", type=str, default="./output", help="Output directory to store model and results")
parser.add_argument("--batch_size", type=int, default=1000, help="Batch size for training and transformation")
parser.add_argument("--split_ratio", type=float, default=0.9, help="Train/test split ratio")
parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
parser.add_argument("--pretrain", type=int, default=50, help="Number of pre-training epochs/VAMP only")
parser.add_argument("--seed", type=int, default=42, help="Random seed")

args = parser.parse_args()
out_path = os.path.join(args.output_dir, datetime.now().strftime("%m_%d_%H_%M"), args.run_name)
os.makedirs(out_path, exist_ok=True)
with open(os.path.join(out_path, 'train_args.txt'), 'w') as f:
    f.write(pprint.pformat(vars(args)))

print('Loading data ...')
files = glob.glob(os.path.join(args.data_dir, '*.pickle'))
dataset = []
for file in files:
    try:
        with open(file, 'rb') as f:
            traj_data = pickle.load(f)
        dataset.append(traj_data)
    except Exception as e:
        print(f"Error loading file {file}: {e}")
pairs = LaggedDataset(dataset,lag=args.lag)
print('Initializing model ...')
torch.manual_seed(args.seed)
torch.cuda.manual_seed(args.seed)
if args.model.lower() == 'gotennet':
    lobe = torch.nn.Sequential(
        GotenNet(rbf_cutoff=args.rbf_cutoff,n_interactions=args.interact,lmax=args.lmax,radial_basis='expnorm',activation='swish',n_atom_basis=args.node,n_rbf=8,num_heads=args.head),
        out_state_rep(s_in=args.node,s_out=args.out)
    )
elif args.model.lower() == 'egnn':
    lobe = EGNN(in_node_nf=1, hidden_nf=args.node, out_node_nf=args.out, sphere_dim=3, n_layers=args.interact)
elif args.model.lower() == 'e3nn':
    lobe = E3NN(rbf_cutoff=args.rbf_cutoff, smooth_cutoff=True, mul=args.head, layers=args.interact, lmax=args.lmax, pool_nodes=True, node_dim=args.node, normalize=True)
elif args.model.lower() == 'gat':
    lobe = GAT(in_channels=args.node, hidden_channels=args.node, num_layers=args.interact, out_channels=args.out, heads=args.head)
elif args.model.lower() == 'schnet':
    lobe = SchNet(hidden_channels=args.node,num_filters=args.head,num_interactions=args.interact,num_gaussians=8,cutoff=args.rbf_cutoff,out_dim=args.out,sphere_dim=3)
lobe.to(device)

split_train = int(len(pairs)*args.split_ratio)
train_data, test_data = torch.utils.data.random_split(pairs,[split_train,len(pairs)-split_train])
train_loader = DataLoader(train_data,batch_size=args.batch_size,shuffle=True)
test_loader = DataLoader(test_data,batch_size=len(test_data),shuffle=False)
optimizer = torch.optim.AdamW(lobe.parameters(),lr = args.lr)
vamploss = VAMPloss()

loss_train = []
loss_test = []
vec = []
dispersion = None

for epoch in tqdm(range(args.epochs)):
    print(f"Epoch: {epoch}\n---------")
    if epoch == args.pretrain: #pre train finish
        dispersion = DisLoss(feat_dim=3,n_states=args.out,device=device,beta=0.01)
        optimizer = torch.optim.AdamW(lobe.parameters(),lr = args.lr) # restart optimizer

    train_score = train_step(data_loader=train_loader, 
        model=lobe, 
        loss_vamp=vamploss,
        loss_dis=dispersion,
        optimizer=optimizer,
        device=device
    )
    loss_train.append(train_score)
    test_score = test_step(data_loader=test_loader,
        model=lobe,
        loss_vamp=vamploss,
        loss_dis=dispersion,
        device=device
    )
    loss_test.append(test_score)
    if epoch %10 == 9:
        torch.save(lobe.state_dict(), os.path.join(out_path, 'model_ep%i.pt'%(epoch+1)))

with open(os.path.join(out_path, 'loss_train.pickle'),'wb') as f:
    pickle.dump(loss_train,f)
with open(os.path.join(out_path, 'loss_test.pickle'),'wb') as f:
    pickle.dump(loss_test,f)

proj_data = []
for data in dataset:
    proj_data.extend(data)
proj_loader = DataLoader(proj_data,batch_size=args.batch_size,shuffle=False)

rep = []
labels = []
lobe.eval()
with torch.inference_mode():
    for data in dataset:
        traj_fuzzy = []
        traj_rep = []
        proj_loader = DataLoader(data,batch_size=args.batch_size,shuffle=False)
        for batch in proj_loader:
            batch = batch.to(device)
            embed,represent = lobe(batch)
            traj_fuzzy.append(embed.detach().cpu())
            traj_rep.append(represent.detach().cpu())
        labels.append(torch.argmax(torch.cat(traj_fuzzy,dim=0), dim=-1))
        rep.append(torch.cat(traj_rep,dim=0))
with open(os.path.join(out_path, 'labels.pickle'),'wb') as f:
    pickle.dump(labels.detach().cpu().numpy(),f)
with open(os.path.join(out_path, 'hypersphere.pickle'),'wb') as f:
    pickle.dump(rep.detach().cpu().numpy(),f)
    
rep = torch.cat(rep,dim=0).to(device)
labels = torch.cat(labels,dim=0).to(device)
dispersion.eval()
ld = dispersion(rep,labels)
with open(os.path.join(out_path, 'prototype.pickle'),'wb') as f:
    pickle.dump(ld['prototype'].detach().cpu().numpy(),f)

import gc, torch
torch.cuda.empty_cache()
gc.collect()
