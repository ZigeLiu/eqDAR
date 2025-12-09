from torch.utils.data import Dataset

class LaggedDataset(Dataset):
    def __init__(self, data_groups,lag=1):
        """
        Args:
            data_groups (list): A list of lists, where each sublist is a group of Data objects.
        """
        super().__init__() 
        self.lag = lag
        self.data_groups = data_groups
        self.group_sizes = [len(group)-self.lag for group in data_groups]
        self.cumulative_sizes = [sum(self.group_sizes[:i]) for i in range(len(self.group_sizes) + 1)]
       
    def __len__(self):
        # Total number of graphs across all groups
        return sum(self.group_sizes)

    def __getitem__(self, idx):
        # Find the group corresponding to the given index
        for group_idx, (start, end) in enumerate(zip(self.cumulative_sizes[:-1], self.cumulative_sizes[1:])):
            if start <= idx < end:
                group_offset = idx - start
                x = self.data_groups[group_idx][group_offset]
                y = self.data_groups[group_idx][group_offset + self.lag]
                return [x,y]
        raise IndexError(f"Index {idx} out of range")