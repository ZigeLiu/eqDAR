import argparse
import numpy as np
import yaml
import mdtraj as md

parser = argparse.ArgumentParser()
parser.add_argument("--pdb_file", type=str, default="./fixed.pdb", help="Path to the PDB file")
parser.add_argument("--out", type=str, default=None, help="Output path")
args = parser.parse_args()

if args.out is None:
    args.out = args.pdb_file.replace('.pdb', '_info.yaml')

print("Reading and processing PDB file...")
z_str = []
ele_str = []
red_str = []
chain_str = []
all_length = {}
top = md.load(args.pdb_file)
for chain in top.topology.chains:
    all_length[chain.chain_id] = len(list(chain.residues))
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
lines = {}
lines["file"] = {
            "pdb_file": args.pdb_file,
            "num_atoms": len(z_num),
            "num_chains": len(np.unique(chain_num)),
            "out": args.out
            }
count = 0 
for chain in dic_chain.keys():
    try:
        chain_id = dic_chain[chain]
        chain_mask = (chain_num == chain_id) # atomic index
        chain_red = red_num[chain_mask] # atomic residue 
        containe_nonstandard = np.isin(chain_red, pro_red_num)
        containe_nonstandard = np.unique(chain_red[~containe_nonstandard]) if len(chain_red[~containe_nonstandard]) > 0 else []
        contained = []
        for id in containe_nonstandard:
            for key in dic_red.keys():
                if dic_red[key] == id:
                    contained.append(str(key))
        lines[f"chain_{str(chain_id)}"] = {
            "chain": str(chain),
            "num_atoms": int(np.sum(chain_mask)),
            "num_residues": int(all_length[chain]),
            "contains_nonstandard_residues": contained,
            "atom selection": "CA" if len(containe_nonstandard) == 0 else "heavy",
            "cg_degree": 1,
            "distance_cutoff": 0.5
        }
        count += 1
    except Exception as e:
        print(f"Error processing chain {chain}: {e}. Skipping this chain.")
print(f"Parsed {count} chains from the PDB file. Writing into output file...")
with open(args.out, "w", encoding="utf-8") as f:
    yaml.safe_dump(lines, f, sort_keys=False, default_flow_style=False)