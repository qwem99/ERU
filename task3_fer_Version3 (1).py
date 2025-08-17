"""
TASK 3: Facial Expression Recognition (FER) with Feature Extraction + ANN

"""

import os
import numpy as np
import cv2
from tqdm import tqdm
from skimage.feature import local_binary_pattern, hog
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import torch
import torch.nn as nn
import torch.optim as optim

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# ---- Data loading and preprocessing ----
def load_fer2013(data_dir="fer2013_subset"):
    """
    Download FER2013: https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data
    Unpack and arrange as: fer2013_subset/{emotion}/{img_files}
    """
    emotions = ["angry","disgust","fear","happy","sad","surprise","neutral"]
    X, y = [], []
    for idx, emotion in enumerate(emotions):
        folder = os.path.join(data_dir, emotion)
        if not os.path.exists(folder): continue
        for fname in os.listdir(folder):
            fpath = os.path.join(folder, fname)
            img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
            if img is None: continue
            # Preprocessing: resize, histogram equalization
            img = cv2.resize(img, (48,48))
            img = cv2.equalizeHist(img)
            # Optional: Face alignment (see below)
            X.append(img)
            y.append(idx)
    X = np.array(X)
    y = np.array(y)
    return X, y, emotions

# ---- Optional: Face alignment using dlib or mediapipe (landmarks) ----
def align_face(img):
    """
    Optional. Use dlib or mediapipe for face alignment.
    Not implemented here due to external model requirements.
    Example (for reference only):
    - https://github.com/ageitgey/face_recognition/blob/master/examples/face_alignment.py
    - https://google.github.io/mediapipe/solutions/face_mesh.html
    """
    return img  # No alignment applied

# ---- Feature extraction ----
def extract_lbp(images):
    features = []
    for img in images:
        lbp = local_binary_pattern(img, 8, 1, method='uniform')
        (hist, _) = np.histogram(lbp.ravel(), bins=np.arange(0, 11), range=(0,10))
        hist = hist.astype('float')
        hist /= (hist.sum() + 1e-6)
        features.append(hist)
    return np.array(features)

def extract_hog(images):
    features = []
    for img in images:
        fd = hog(img, orientations=8, pixels_per_cell=(8,8), cells_per_block=(2,2), feature_vector=True)
        features.append(fd)
    return np.array(features)

# ---- Simple ANN ----
class SimpleANN(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )
    def forward(self, x):
        return self.fc(x)

def train_ann(X_train, y_train, input_dim, num_classes, epochs=20, batch_size=32):
    model = SimpleANN(input_dim, num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    dataset = torch.utils.data.TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for xb, yb in loader:
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(loader):.4f}")
    return model

def evaluate_ann(model, X_test, y_test, emotions):
    model.eval()
    with torch.no_grad():
        X_tensor = torch.tensor(X_test, dtype=torch.float32)
        outputs = model(X_tensor)
        _, y_pred = torch.max(outputs, 1)
        y_pred = y_pred.numpy()
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred, average="weighted", zero_division=0))
    print("Recall:", recall_score(y_test, y_pred, average="weighted", zero_division=0))
    print("F1-score:", f1_score(y_test, y_pred, average="weighted", zero_division=0))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred, target_names=emotions, zero_division=0))

# ---- Real-time FER (bonus) using webcam ----
def real_time_fer(model, feature_fn, emotions):
    """
    Optional: Real-time facial expression recognition using webcam.
    Requires OpenCV and a trained model.
    """
    print("Starting real-time FER (press 'q' to quit)...")
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret: break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face = cv2.resize(gray, (48,48))
        face = cv2.equalizeHist(face)
        # Optional: apply align_face(face)
        feat = feature_fn([face])
        feat = torch.tensor(feat, dtype=torch.float32)
        with torch.no_grad():
            out = model(feat)
            _, pred = torch.max(out, 1)
        label = emotions[pred.item()]
        cv2.putText(frame, label, (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.imshow("FER", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    X, y, emotions = load_fer2013()  # Prepare the dataset as described above!
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    print(f"Samples: train={len(X_train)}, test={len(X_test)}")

    print("Extracting LBP features...")
    Xtr_lbp = extract_lbp(X_train)
    Xte_lbp = extract_lbp(X_test)
    print("Training ANN (LBP features)")
    ann_lbp = train_ann(Xtr_lbp, y_train, Xtr_lbp.shape[1], len(emotions))
    print("LBP ANN Evaluation:")
    evaluate_ann(ann_lbp, Xte_lbp, y_test, emotions)
    print("="*40)
    print("Extracting HOG features...")
    Xtr_hog = extract_hog(X_train)
    Xte_hog = extract_hog(X_test)
    print("Training ANN (HOG features)")
    ann_hog = train_ann(Xtr_hog, y_train, Xtr_hog.shape[1], len(emotions))
    print("HOG ANN Evaluation:")
    evaluate_ann(ann_hog, Xte_hog, y_test, emotions)
    print("="*40)
    print("Performance comparison: Review metrics above. LBP is fast/compact, HOG captures structure better. Deep CNNs can outperform handcrafted features at the cost of compute/data.")
    #enable real-time FER :
    real_time_fer(ann_lbp, extract_lbp, emotions)