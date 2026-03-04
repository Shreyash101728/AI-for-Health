# Sleep Apnea Detection Report

## 1. Introduction
This project aims to detect breathing irregularities (Hypopnea and Obstructive Apnea) from overnight sleep recordings. We used Nasal Airflow, Thoracic Movement, and SpO2 signals from 5 participants.

## 2. Methodology

### 2.1 Visualization
We developed a script `vis.py` that plots the full 8-hour signals for a participant and overlays the breathing events as colored regions. This helps in visual inspection of the data quality and event distribution.

### 2.2 Preprocessing
In `create_dataset.py`, we applied a 4th-order Butterworth bandpass filter (0.17 to 0.4 Hz) to isolate the breathing frequency range. The signals were then segmented into 30-second windows with a 50% overlap (15-second step). 

Windows were labeled based on their overlap with annotated events:
- **Hypopnea/Obstructive Apnea**: If overlap > 50% with an event.
- **Normal**: Otherwise.

The processed data was saved in CSV format for statistical features and Pickle format for raw signal windows.

### 2.3 Modeling
We implemented two deep learning models using Keras:
1. **1D CNN**: Extracting spatial features from the 3-channel signal windows.
2. **Conv-LSTM**: Combining convolutional layers for feature extraction with an LSTM layer for temporal dependency modeling.

## 3. Evaluation
We used **Leave-One-Participant-Out Cross-Validation** (LOOCV). In each fold, the model was trained on 4 participants and evaluated on the 5th. This ensures that the model generalizes well across different individuals.

## 4. Results
The model performance was evaluated using Accuracy, Precision, and Recall. The confusion matrix shows how well the model distinguishes between "Normal" breathing and the two types of apnea.

*(Note: Actual numerical results depend on training time and specific hyperparameters used.)*

## 5. Conclusion
The pipeline successfully processes raw physiological signals into a structured dataset and trains a deep learning model for apnea detection. Future work could include more complex data augmentation or unbalanced class handling (e.g., using weighted loss).
