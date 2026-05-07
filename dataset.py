import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from PIL import Image
import numpy as np
import json

class ArabicOCRDataset(Dataset):
    def __init__(self, csv_path, vocab_path, height=32):
        self.metadata = pd.read_csv(csv_path)
        with open(vocab_path, 'r', encoding='utf-8') as f:
            self.vocab = json.load(f)
        self.height = height
        self.idx_to_char = {v: k for k, v in self.vocab.items()}
    
    def __len__(self):
        return len(self.metadata)
    
    def __getitem__(self, idx):
        # Load image
        img = Image.open(self.metadata.iloc[idx]['image_path']).convert('L')
        # Resize to fixed height
        w, h = img.size
        new_w = int(w * self.height / h)
        img = img.resize((new_w, self.height), Image.Resampling.LANCZOS)
        # Normalize to [0,1]
        img = np.array(img, dtype=np.float32) / 255.0
        img = torch.from_numpy(img).unsqueeze(0)  # (1, H, W)
        
        # Encode label
        label = self.metadata.iloc[idx]['label']
        label = [self.vocab.get(c, self.vocab['blank']) for c in label]
        label = torch.tensor(label, dtype=torch.long)
        
        return img, label, new_w, self.metadata.iloc[idx]['label']

def collate_fn(batch):
    imgs, labels, widths, raw = zip(*batch)
    
    # Pad images to max width
    max_w = max(i.size(2) for i in imgs)
    padded_imgs = []
    for img in imgs:
        pad = max_w - img.size(2)
        padded_imgs.append(torch.nn.functional.pad(img, (0, pad), value=1.0))
    imgs = torch.stack(padded_imgs)
    
    # Pad labels
    max_l = max(len(l) for l in labels)
    padded_labels = []
    for l in labels:
        padded_labels.append(torch.cat([l, torch.zeros(max_l - len(l), dtype=torch.long)]))
    labels = torch.stack(padded_labels)
    
    return imgs, labels, torch.tensor(widths), torch.tensor([len(l) for l in labels]), raw

def get_dataloader(csv_path, vocab_path, batch_size=32, shuffle=True):
    dataset = ArabicOCRDataset(csv_path, vocab_path)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)