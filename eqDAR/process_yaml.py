import numpy as np
import torch
from torch_geometric.data import Data
import mdtraj as md
import pickle, glob, os
from tqdm import tqdm   
if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')
import yaml
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--pdb_file", type=str, default="./fixed.pdb", help="Path to the PDB file")
parser.add_argument('--config', type=str, default=None, help='Path to the configuration YAML file')
parser.add_argument("--cutoff", type=float, default=0.5, help="Universal cutoff distance in nm")
parser.add_argument("--cg_degree", type=int, default=1, help="Universal Coarse-graining degree")
parser.add_argument("--input_dir", type=str, default="./traj_dt1ns", help="Input directory containing trajectory files")
parser.add_argument("--output_dir", type=str, default="./graph", help="Output directory for processed data")
args = parser.parse_args()

pdb_file = args.pdb_file
input_dir = args.input_dir
output_dir = args.output_dir
os.makedirs(output_dir, exist_ok=True)

if args.config:
    config = {}
    with open(args.config, 'r') as f:
        loaded = yaml.safe_load(f)
    for key in loaded.keys():
        if key == "file":
            continue
        else:
            config[key.split("_")[1]] = {
                "atom_selection": loaded[key]["atom selection"],
                "cg_degree": loaded[key]["cg_degree"],
                "distance_cutoff": loaded[key]["distance_cutoff"]
            }
else:
    config = {'all': {
        "atom_selection": "auto",
        "cg_degree": args.cg_degree,
        "distance_cutoff": args.cutoff
    }}

def average_position(positions, box):
    box_inv = np.linalg.inv(box)
    frac = positions @ box_inv.T  # shape (N, 3)
    frac0 = frac[0]
    delta = frac - frac0
    delta -= np.round(delta)  
    frac_unwrapped = frac0 + delta
    center_frac = frac_unwrapped.mean(axis=0)
    center_cart = center_frac @ box.T
    return center_cart

def find_cg_pos(ca_pos,chain_cg_degree,box,node_chain):
    """
    Calculate coarse-grained positions and indices.
    Accepts/returns cartesian coordinates while operates on reciprocal space .
    """
    cg_pos = []
    cg_index = []
    count = 0
    for i in range(node_chain.max()+1):
        chain_mask = np.where(node_chain == i)[0]
        chain_pos = ca_pos[chain_mask]
        cg_degree = chain_cg_degree[i]
        for j in range(len(chain_pos)//cg_degree+int(len(chain_pos)%cg_degree !=0)):
            window = chain_pos[j*cg_degree:(j+1)*cg_degree]
            cg_index.extend([count]*len(window))
            count += 1
            if len(window) == 1:
                cg_pos.append(window[0])
            else:
                cg_pos.append(average_position(window,box))
    return np.array(cg_pos), np.array(cg_index)

def periodic_boundary(diff, box):
    box_inv = torch.linalg.inv(box)
    diff_frac =  torch.einsum('ij,nmj->nmi', box_inv, diff)
    diff_frac -= torch.round(diff_frac)
    diff = torch.einsum('ij,nmj->nmi', box, diff_frac)
    return diff 

def find_neighbors(pos, box, chain_distance_cutoff, max_num_neighbors=20, loop=True, direction="source_to_target"):
    N = pos.size(0)
    diff = pos.unsqueeze(0) - pos.unsqueeze(1)  # [N, N, 3]
    diff = periodic_boundary(diff, box)
    dist2 = (diff ** 2).sum(dim=-1)  # [N, N]
    mask = (dist2 < chain_distance_cutoff ** 2)
    if not loop:
        mask &= ~torch.eye(N, dtype=torch.bool, device=pos.device)

    edge_index_list = []
    edge_weight_list = []
    diff_list = []

    for i in range(N):
        valid = mask[i]  # [N]
        d2 = dist2[i][valid]  # distances to neighbors
        j_indices = valid.nonzero(as_tuple=False).squeeze(1)  # neighbor indices

        if d2.numel() > max_num_neighbors:
            topk = torch.topk(d2, max_num_neighbors, largest=False)
            j_indices = j_indices[topk.indices]
            d2 = d2[topk.indices]

        i_indices = torch.full_like(j_indices, i)

        edge_index_list.append(torch.stack([i_indices, j_indices], dim=0))
        edge_weight_list.append(d2.sqrt())
        diff_list.append(diff[i, j_indices])

    edge_index = torch.cat(edge_index_list, dim=1)  # [2, E]
    edge_weight = torch.cat(edge_weight_list)       # [E]
    displacement = torch.cat(diff_list, dim=0)      # [E, 3]

    if direction == "source_to_target":
        pass  
    elif direction == "target_to_source":
        edge_index = edge_index[[1, 0]]
        displacement = -displacement
    else:
        raise ValueError("Invalid direction")

    return edge_index, edge_weight, displacement

print("Reading and processing PDB file...")
z_str = []
ele_str = []
red_str = []
chain_str = []
top = md.load(pdb_file)
for chain in top.topology.chains:
    for residue in chain.residues:
        for atom in residue.atoms:
            z_str.append(atom.name)
            ele_str.append(atom.element.symbol)
            red_str.append(residue.name)
            chain_str.append(chain.chain_id)

dic_atom = {e:i for i, e in enumerate(np.unique(z_str))}
z_num = np.array([dic_atom[name] for name in z_str])
dic_red = {e:i for i, e in enumerate(np.unique(red_str))}
red_num = np.array([dic_red[name] for name in red_str])
dic_ele = {e:i for i, e in enumerate(np.unique(ele_str))}
ele_num = np.array([dic_ele[name] for name in ele_str])
dic_chain = {e:i for i,e in enumerate(np.unique(chain_str))}
chain_num = np.array([dic_chain[name] for name in chain_str])

pro_red = np.array(['ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS',
                    'ILE', 'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP',
                    'TYR', 'VAL'])
pro_red_num = np.array([dic_red[name] for name in pro_red if name in dic_red.keys()])

all_chain = []
for chain in dic_chain.keys():
    chain_id = dic_chain[chain]
    chain_mask = (chain_num == chain_id) # atomic
    chain_red = red_num[chain_mask] # atomic
    if args.config and str(chain_id) in config.keys():
        if config[str(chain_id)]["atom_selection"] == "CA":
            chain_mask &= (z_num == dic_atom['CA'])  # CA atom
            chain_emb = red_num[chain_mask]
            mode = 'CA'
        elif config[str(chain_id)]["atom_selection"] == "heavy":
            chain_mask &= (ele_num != dic_ele['H'])  # heavy atom
            chain_emb = ele_num[chain_mask]
            mode = 'heavy'
        else:
            try:
                atom_indices = top.topology.select(config[str(chain_id)]["atom_selection"]) # following mdtraj grammar
                selection = np.zeros(len(chain_mask), dtype=bool)
                selection[atom_indices] = True
                chain_mask &= selection
                chain_emb = ele_num[chain_mask]
                mode = 'heavy'
            except Exception as e:
                print(f"Error parsing selection for chain {chain_id}: {e} with {config[str(chain_id)]['atom_selection']}. Using CA.")
                chain_mask &= (ele_num != dic_ele['CA'])  
                chain_emb = ele_num[chain_mask]
                mode = 'CA'
    elif (args.config and str(chain_id) not in config.keys()) or (not args.config):
        print(f"Chain {chain_id} not found in config. Please check your config. Using auto selection to continue.")
        if not np.any(np.isin(np.unique(chain_red), pro_red_num)): # permits nonstandard residues
            chain_mask &= (ele_num != dic_ele['H'])  # heavy atom
            chain_emb = ele_num[chain_mask]
            mode = 'heavy'
        else:
            chain_mask &= (z_num == dic_atom['CA'])  # CA atom
            chain_emb = red_num[chain_mask]
            mode = 'CA'
    print(f"chain: {chain}, num_atoms: {len(chain_emb)}")
    all_chain.append({
        'chain id': chain_id,
        'selection mode': mode,
        'cg_degree': config[str(chain_id)]["cg_degree"] if args.config and str(chain_id) in config.keys() else args.cg_degree,
        'distance_cutoff': config[str(chain_id)]["distance_cutoff"] if args.config and str(chain_id) in config.keys() else args.cutoff,
        'chain embed': chain_emb,
        'chain selection mask': chain_mask # global atomic mask
    })

with open(os.path.join(output_dir, 'all_chain_nodes.pickle'),'wb') as f:
    pickle.dump(all_chain,f)

node_embed = []
chain_cg_degree = []
chain_distance_cutoff = []
node_mask = np.zeros(len(z_num), dtype=bool)
for chain in all_chain:
    if chain['selection mode'] == 'CA':
        node_embed.extend(chain['chain embed'])
    elif chain['selection mode'] == 'heavy':
        node_embed.extend(chain['chain embed']+20)  # offset for heavy atoms
    chain_cg_degree.append(chain['cg_degree'])
    chain_distance_cutoff += [chain['distance_cutoff']]*len(chain['chain embed'])
    node_mask += chain['chain selection mask']
node_embed = np.array(node_embed)
node_mask = np.array(node_mask)
chain_distance_cutoff = np.array(chain_distance_cutoff)
node_chain = chain_num[node_mask]
# make a list of cutoff distance to build mask
# construct molecular graph
print("Generating molecular graphs...")
files = list(glob.glob(os.path.join(input_dir, "*.xtc")))+list(glob.glob(os.path.join(input_dir, "*.dcd")))

for i,file in tqdm(enumerate(files)):
    traj = md.load(file,top=pdb_file)
    traj_data = []
    pos = traj.xyz
    for xyz in pos:
        sele_pos = xyz[node_mask]
        cg_pos, cg_index = find_cg_pos(sele_pos,chain_cg_degree,box=traj.unitcell_vectors[0],node_chain=node_chain)
        edge_index, edge_weight, edge_vec = find_neighbors(torch.tensor(cg_pos),torch.tensor(traj.unitcell_vectors[0]), torch.tensor(chain_distance_cutoff))
        traj_data.append(Data(z=torch.tensor(node_embed),
                              pos=torch.tensor(cg_pos),
                              cg_index = torch.tensor(cg_index),
                              edge_index = edge_index,
                              edge_weight = edge_weight,
                              edge_vec = edge_vec
                              ))
    with open(os.path.join(output_dir, 'traj_%i.pickle'%i),'wb') as f:
        pickle.dump(traj_data,f)