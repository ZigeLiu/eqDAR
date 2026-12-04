# eqDAR implementation: Geometric Deep Learning of Molecular Mechanisms and Transition States of Protein Conformational Changes

## Graph construction
Start by inspecting your PDB file and generating a YAML configuration file:
```bash
python eqDAR/inspect_pdb.py --pdb_file your_pdb.pdb
```
This generates `your_pdb_info.yaml`, which contains system information and a prefilled configuration. Open the file and adjust `atom_selection`, `cg_degree`, and `distance_cutoff` for each chain to focus the graphs on the regions of interest. Then construct the graphs using the modified configuration:
```bash
python eqDAR/process_yaml.py --pdb_file your_pdb.pdb --config your_pdb_info.yaml --input_dir path/to/your/trajs --output_dir path/to/your/data
```
The generated graphs are saved as lists in pickle files.

## Model training
Adjust the parameters in `train.sh` to suit your needs, then run the following command to train the eqDAR model:
```bash
bash train.sh
```

## Checking results and attention analysis
The Jupyter notebook provides examples of how to inspect the hyperspheres, calculate out-of-distribution (OOD) scores, and extract attention scores for analysis after training. Corresponding model checkpoints are available at [zenodo](10.5281/zenodo.24606620).
