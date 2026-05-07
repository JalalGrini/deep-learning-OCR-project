# Arabic OCR Dataset (10k Images) - Member 1

High-quality synthetic dataset for Arabic and Moroccan Darija OCR model training.

## Project Structure
```
ocr_arabic_10k/
├── done/                      # Generated outputs (sent separately via ZIP)
│   ├── data/
│   │   ├── train/ (7000 images)
│   │   ├── val/ (1500 images)
│   │   └── test/ (1500 images)
│   ├── metadata/
│   │   ├── train.csv
│   │   ├── val.csv
│   │   └── test.csv
│   └── vocab.json
├── generate_dataset.py       # Dataset generation script (already run)
├── dataset.py                # PyTorch DataLoader (for Member 2)
├── visualize.py              # Sample visualization
├── requirements.txt          # Dependencies
└── README.md

```

## Setup for Member 2

1. **Extract the ZIP file** sent by Member 1 to get the `done/` folder
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Use the DataLoader:
   ```python
   from dataset import get_dataloader
   train_loader = get_dataloader("done/metadata/train.csv", "done/vocab.json")
   for imgs, labels, widths, label_lengths, raw_labels in train_loader:
       # Train model
       pass
   ```

## Dataset Specs
- **10,000 images** (7k train, 1.5k val, 1.5k test)
- **Height**: 48px (fixed), variable width
- **Format**: PNG, grayscale
- **Vocabulary**: 64 unique characters
- **Unique texts**: 7,552 (diverse Arabic & Darija phrases)

### Categories
- 2,500 Arabic standard phrases
- 2,500 Moroccan Darija phrases  
- 1,500 isolated words
- 1,500 numbers/digits
- 1,000 long phrases
- 1,000 short phrases

### Augmentations Applied
- Fonts: Noto Naskh Arabic, Arial, Tahoma, Traditional Arabic
- Font size: 20-48px
- Noise: 0-8% Gaussian (70% of images)
- Blur: Gaussian (20% of images)
- Rotation: -5° to +5° (30% of images)
- Padding: 5-25px
- Backgrounds: Solid/vertical gradient
- Contrast: 0.8-1.2 (20% of images)
- Erosion/dilation (5% of images)

## Notes
- Dataset already generated - Member 2 doesn't need to run `generate_dataset.py`
- Training time (Colab GPU): ~1.5-2 hours
- All data files are in `done/` folder (sent via ZIP separately)