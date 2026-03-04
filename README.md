# Health Sensing Internship Assignment

A project to detect breathing irregularities during sleep using physiological signals.

## Directory Structure

```
Project Root/
|-- Data/                   # Original participant data (AP01-AP05)
|-- Dataset/
|   |-- breathing_dataset.csv     # Features with apnea labels
|   |-- sleep_stage_dataset.csv   # Features with sleep stage labels
|   |-- raw_windows.pkl           # Raw signals for deep learning
|-- Visualizations/
|   |-- AP01_visualization.pdf    # Full-night signal plots
|-- models/
|   |-- cnn_model.py              # Simple 1D-CNN implementation
|   |-- conv_lstm_model.py        # Conv-LSTM implementation
|-- scripts/
|   |-- vis.py                    # Visualization script
|   |-- create_dataset.py         # Filtering and windowing script
|   |-- train_model.py            # LOOCV training script
|-- README.md
|-- requirements.txt
|-- report.md                     # Final project report
```

## How to use

1. **Install requirements**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run Visualization**:
   ```bash
   python scripts/vis.py -name Data/AP01
   ```

3. **Generate Datasets**:
   ```bash
   python scripts/create_dataset.py -in_dir Data -out_dir Dataset
   ```

4. **Train Model**:
   ```bash
   python scripts/train_model.py
   ```

