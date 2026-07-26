import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# ==========================================
# 1. Custom PyTorch Dataset Class
# ==========================================
class BowlingSequenceDataset(Dataset):
    def __init__(self, dataset_path):
        data = np.load(dataset_path, allow_pickle=True)
        self.sequences = data['sequences']
        self.labels = data['labels']

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        
        # Normalize coordinates relative to neck/hip center to make model scale-invariant
        if len(seq) > 0:
            hip_center = (seq[:, 22:24] + seq[:, 24:26]) / 2.0  # Avg of hips (idxs 11, 12 in 2D)
            seq = seq - np.tile(hip_center, (1, 17))
            
        label = self.labels[idx]
        return torch.tensor(seq, dtype=torch.float32), torch.tensor(label, dtype=torch.long)

# Helper function to collate dynamic sequence lengths into mini-batches
def pad_collate_fn(batch):
    sequences, labels = zip(*batch)
    lengths = [len(s) for s in sequences]
    max_len = max(lengths)
    
    padded_seqs = torch.zeros(len(sequences), max_len, 34)
    for i, seq in enumerate(sequences):
        padded_seqs[i, :lengths[i], :] = seq
        
    return padded_seqs, torch.tensor(labels, dtype=torch.long), torch.tensor(lengths)

# ==========================================
# 2. LSTM Classifier Architecture
# ==========================================
class BowlingActionClassifier(nn.Module):
    def __init__(self, input_dim=34, hidden_dim=64, num_classes=2, num_layers=2):
        super(BowlingActionClassifier, self).__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes)
        )

    def forward(self, x, lengths):
        # Pack sequence to handle varying clip lengths efficiently
        packed_input = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        packed_output, (hn, cn) = self.lstm(packed_input)
        
        # Take final hidden state from top LSTM layer
        out = self.fc(hn[-1])
        return out

# ==========================================
# 3. Training Loop
# ==========================================
def train_model():
    DATASET_PATH = r"C:\Users\sachi\OneDrive\Desktop\bowling\dataset\bowling_dataset.npz"
    MODEL_SAVE_PATH = r"C:\Users\sachi\OneDrive\Desktop\bowling\bowling_lstm_model.pth"
    
    dataset = BowlingSequenceDataset(DATASET_PATH)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=pad_collate_fn)
    
    model = BowlingActionClassifier(input_dim=34, hidden_dim=64, num_classes=2)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 30
    print(f"🚀 Starting LSTM Model Training on {len(dataset)} sequences...\n")
    
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        correct = 0
        total = 0
        
        for seqs, labels, lengths in dataloader:
            optimizer.zero_grad()
            
            outputs = model(seqs, lengths)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        acc = (correct / total) * 100
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1}/{epochs}] | Loss: {total_loss/len(dataloader):.4f} | Accuracy: {acc:.2f}%")
            
    # Save trained weights
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"\n✅ Training Complete! Trained PyTorch model saved to '{MODEL_SAVE_PATH}'")

if __name__ == "__main__":
    train_model()