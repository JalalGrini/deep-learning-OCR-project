import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
import random

def visualize_samples(csv_path, num_samples=10):
    df = pd.read_csv(csv_path)
    samples = df.sample(min(num_samples, len(df)))
    
    cols = 5
    rows = (num_samples + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3*rows))
    axes = axes.flatten()
    
    for ax, (_, row) in zip(axes, samples.iterrows()):
        img = Image.open(row['image_path'])
        ax.imshow(img, cmap='gray')
        ax.set_title(f"{row['category']}\n{row['label'][:30]}...", fontsize=8)
        ax.axis('off')
    
    for ax in axes[len(samples):]:
        ax.axis('off')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    visualize_samples("metadata/train.csv")