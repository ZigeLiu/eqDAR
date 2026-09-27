import torch
import torch.nn as nn
import torch.nn.functional as F
from tseqdar.loss import global_vamp

def train_step(model: torch.nn.Module,
               data_loader: torch.utils.data.DataLoader,
               optimizer: torch.optim.Optimizer,
               device,
               loss_vamp: torch.nn.Module = None,
               loss_dis: torch.nn.Module = None,
               ):
    if loss_vamp is not None: loss_vamp.train()
    if loss_dis  is not None: loss_dis.train()
    model.train()
    train_loss_dis = 0.0
    train_loss_vamp = []
    for batch in data_loader:
        d0 = batch[0].to(device)
        d1 = batch[1].to(device)
        
        prob0, rep0 = model(d0)
        prob1, _ = model(d1)

        lv = loss_vamp(prob0, prob1) if loss_vamp is not None else {'score':prob0.new_tensor([0.0])}
        labels = torch.argmax(prob0, dim=-1).detach()
        rep0   = F.normalize(rep0, p=2, dim=-1, eps=1e-8)
        ld = loss_dis(rep0, labels) if loss_dis is not None else {'score':prob0.new_tensor([0.0])}

        loss = lv['score']+ld['score']
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_loss_vamp.append({k: (v.detach() if torch.is_tensor(v) else v)
                        for k, v in lv.items()}) # list of detached dict
        train_loss_dis += ld['score'].detach().item()
    
    with torch.no_grad():
        train_loss_vamp = global_vamp(train_loss_vamp)
    train_loss_dis /= len(data_loader)
    print(f"Train loss vamp: {train_loss_vamp:.5f} ")
    print(f"Train loss disp: {train_loss_dis:.5f} ")

    return train_loss_vamp.cpu(), train_loss_dis

def test_step(data_loader: torch.utils.data.DataLoader,
                model: torch.nn.Module,
                device: torch.device,
                loss_vamp: torch.nn.Module = None,
                loss_dis: torch.nn.Module = None,
                ):
    model.eval()
    if loss_vamp is not None: loss_vamp.eval()
    if loss_dis  is not None: loss_dis.eval()

    test_loss_vamp = 0.0
    test_loss_dis  = 0.0

    with torch.inference_mode(): 
        for batch in data_loader:
            d0 = batch[0].to(device)
            d1 = batch[1].to(device)
            
            prob0, rep0 = model(d0)
            prob1, rep1 = model(d1)
            
            lv = loss_vamp(prob0, prob1) if loss_vamp is not None else {'score':prob0.new_tensor([0.0])}
            labels = torch.argmax(prob0, dim=-1)
            rep0   = F.normalize(rep0, p=2, dim=-1, eps=1e-8)
            ld = loss_dis(rep0, labels) if loss_dis is not None else {'score':prob0.new_tensor([0.0])}
        
            test_loss_vamp += lv['score'].item()
            test_loss_dis += ld['score'].item()
         
        test_loss_vamp /= len(data_loader)
        test_loss_dis /= len(data_loader)
        print(f"Test loss vamp: {test_loss_vamp:.5f}")
        print(f"Test loss disp: {test_loss_dis:.5f}")
        return test_loss_vamp, test_loss_dis