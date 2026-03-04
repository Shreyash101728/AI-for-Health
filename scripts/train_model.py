import os
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from tensorflow import keras

# import my simple 1D CNN model building function
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.cnn_model import build_cnn_model

# simple normalization function
def normalize(arr):
    mn, mx = arr.min(), arr.max()
    if mx - mn == 0:
        return arr
    return (arr - mn) / (mx - mn)

# --- main ---

print("Loading the raw window data (pickle)...")
# This file was made by create_dataset.py and has the actual signal arrays
with open('Dataset/raw_windows.pkl', 'rb') as f:
    data_list = pickle.load(f)

# convert to a dataframe to make splitting by participant easy
df = pd.DataFrame(data_list)

# we only want to classify these 3 main types
target_labels = ['Normal', 'Hypopnea', 'Obstructive Apnea']
df['label'] = df['label'].apply(lambda l: l if l in target_labels else 'Normal')

# map labels to 0, 1, 2
encoder = LabelEncoder()
df['label_id'] = encoder.fit_transform(df['label'])
print("Classes identified:", list(encoder.classes_))

# get list of participants for LOOCV
participants = df['participant'].unique()
print("Participants to iterate:", participants)

results_acc = []
results_prec = []
results_rec = []

# Leave-One-Participant-Out Cross Validation
for test_pid in participants:
    print(f"\n>>>> Fold: testing on participant {test_pid} <<<<")

    # split into train and test
    train_df = df[df['participant'] != test_pid]
    test_df = df[df['participant'] == test_pid]

    # Prepare X (signals) and y (labels)
    # signals are already (960, 3) because of create_dataset.py
    X_train = np.array([normalize(s) for s in train_df['signals']])
    y_train = train_df['label_id'].values

    X_test = np.array([normalize(s) for s in test_df['signals']])
    y_test = test_df['label_id'].values

    print(f"  Training on {len(X_train)} samples, testing on {len(X_test)}")

    # build the cnn from my models folder
    model = build_cnn_model(input_length=960, num_classes=3)

    # train for a few epochs
    model.fit(X_train, y_train, epochs=5, batch_size=32, verbose=1)

    # get predictions
    y_probs = model.predict(X_test)
    y_preds = np.argmax(y_probs, axis=1)

    # calculate metrics
    acc = accuracy_score(y_test, y_preds)
    prec = precision_score(y_test, y_preds, average='macro', zero_division=0)
    rec = recall_score(y_test, y_preds, average='macro', zero_division=0)
    matrix = confusion_matrix(y_test, y_preds)

    print(f"  Accuracy: {acc:.4f}")
    print(f"  Precision (macro): {prec:.4f}")
    print(f"  Recall (macro): {rec:.4f}")
    print("  Confusion Matrix:")
    print(matrix)

    results_acc.append(acc)
    results_prec.append(prec)
    results_rec.append(rec)

print("\n" + "="*30)
print("OVERALL AVERAGE PERFORMANCE")
print(f"Average Accuracy:  {np.mean(results_acc):.4f}")
print(f"Average Precision: {np.mean(results_prec):.4f}")
print(f"Average Recall:    {np.mean(results_rec):.4f}")
print("="*30)
