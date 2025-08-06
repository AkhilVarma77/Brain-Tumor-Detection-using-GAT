import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.data import Data
import torch_geometric.utils
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import numpy as np
import os
from tqdm import tqdm
import sys
from sklearn.metrics import confusion_matrix, roc_curve, auc
import networkx as nx

IMG_SIZE = 64
CLASSES = ['no_tumor', 'tumor']
DATASET_PATH = r"C:\Users\akhil_w6w08s5\OneDrive\Desktop\finalllllllllllllllllllll bio\brain"
MODEL_PATH = 'trained_gat_model.pth'

IN_CHANNELS = 1
HIDDEN_CHANNELS = 32
OUT_CHANNELS = len(CLASSES)
GAT_HEADS = 4
EPOCHS = 20
LEARNING_RATE = 0.005

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

def image_to_graph(image_path: str):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Warning: Could not load image from {image_path}.")
        return None
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    img = img / 255.0
    nodes = img.flatten().astype(np.float32)
    x = torch.tensor(nodes, dtype=torch.float).unsqueeze(1)

    h, w = img.shape
    edge_indices = []
    for r in range(h):
        for c in range(w):
            node_idx = r * w + c
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w:
                        neighbor_node_idx = nr * w + nc
                        edge_indices.append([node_idx, neighbor_node_idx])

    edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
    edge_index = torch_geometric.utils.remove_self_loops(edge_index)[0]
    edge_index = torch_geometric.utils.coalesce(edge_index)
    return Data(x=x, edge_index=edge_index)

class GAT(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, heads=1):
        super(GAT, self).__init__()
        self.gat1 = GATConv(in_channels, hidden_channels, heads=heads, concat=True)
        self.gat2 = GATConv(hidden_channels * heads, out_channels, heads=1, concat=False)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.gat1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.gat2(x, edge_index)
        return F.log_softmax(x.mean(dim=0), dim=-1)

def load_dataset():
    dataset, labels = [], []
    print(f"Loading dataset from: {DATASET_PATH}")
    for cls_idx, cls_name in enumerate(CLASSES):
        folder_path = os.path.join(DATASET_PATH, cls_name)
        if not os.path.isdir(folder_path):
            continue
        image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        for filename in tqdm(image_files, desc=f"Loading {cls_name} images"):
            img_path = os.path.join(folder_path, filename)
            graph_data = image_to_graph(img_path)
            if graph_data is not None:
                dataset.append(graph_data)
                labels.append(cls_idx)
    print(f"Loaded {len(dataset)} images.")
    return dataset, labels

def train_model(model, dataset, labels, epochs):
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = torch.nn.NLLLoss()
    model.to(DEVICE)

    combined = list(zip(dataset, labels))
    np.random.shuffle(combined)
    train_data = combined[:int(0.8*len(combined))]
    val_data = combined[int(0.8*len(combined)):]

    for epoch in range(epochs):
        model.train()
        total_loss, correct = 0, 0
        for graph_data, label in tqdm(train_data, desc=f"Epoch {epoch+1}/{epochs}"):
            graph_data = graph_data.to(DEVICE)
            label = torch.tensor([label], dtype=torch.long).to(DEVICE)
            optimizer.zero_grad()
            out = model(graph_data)
            loss = criterion(out.unsqueeze(0), label)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct += (out.argmax(dim=0).item() == label.item())
        print(f"Epoch {epoch+1}: Loss={total_loss/len(train_data):.4f}, Acc={correct/len(train_data)*100:.2f}%")
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Model saved at {MODEL_PATH}")

def evaluate_model(model, dataset, labels):
    model.eval()
    model.to(DEVICE)
    y_true, y_pred, probs = [], [], []
    with torch.no_grad():
        for graph_data, label in zip(dataset, labels):
            graph_data = graph_data.to(DEVICE)
            out = model(graph_data)
            prob = torch.exp(out).cpu().numpy()
            probs.append(prob[1] if len(CLASSES) > 1 else prob[0])
            y_pred.append(out.argmax(dim=0).item())
            y_true.append(label)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, cmap='Blues', xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    plt.close()

    if len(CLASSES) == 2:
        fpr, tpr, _ = roc_curve(y_true, probs)
        roc_auc = auc(fpr, tpr)
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.2f}', color='orange')
        plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
        plt.title('ROC Curve')
        plt.xlabel('FPR')
        plt.ylabel('TPR')
        plt.legend()
        plt.tight_layout()
        plt.savefig('roc_curve.png')
        plt.close()

def train_and_load_model():
    model = GAT(IN_CHANNELS, HIDDEN_CHANNELS, OUT_CHANNELS, heads=GAT_HEADS)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        model.to(DEVICE)
        model.eval()
        print("Model loaded from disk.")
        return model, CLASSES
    dataset, labels = load_dataset()
    train_model(model, dataset, labels, EPOCHS)
    return model, CLASSES

def classify_image(image_path, model, class_labels, save_graph_path=None):
    model.eval()
    graph_data = image_to_graph(image_path)
    if graph_data is None:
        return "Invalid image", None, None, None
    graph_data = graph_data.to(DEVICE)
    with torch.no_grad():
        output = model(graph_data)
        probabilities = torch.exp(output).cpu().numpy()
        pred_idx = np.argmax(probabilities)
        prediction = class_labels[pred_idx]
        confidence = probabilities[pred_idx] * 100

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE)) / 255.0
    mask = img > 0.6

    edge_index = graph_data.edge_index.cpu().numpy()
    G1 = nx.Graph()
    G1.add_edges_from(edge_index.T)
    pos1 = {i: (c, -r) for i, (r, c) in enumerate([(i // IMG_SIZE, i % IMG_SIZE) for i in range(IMG_SIZE * IMG_SIZE)])}
    color_map1 = ['red' if mask[i // IMG_SIZE, i % IMG_SIZE] else 'skyblue' for i in range(IMG_SIZE * IMG_SIZE)]

    graph_img_filename = os.path.basename(save_graph_path)
    graph_mask_path = save_graph_path.replace(".png", "_mask.png")
    supernode_path = save_graph_path.replace(".png", "_supernode.png")

    if save_graph_path:
        # Pixel-wise Graph
        plt.figure(figsize=(6, 6))
        nx.draw(G1, pos1, node_color=color_map1, node_size=10, edge_color='gray', with_labels=False)
        plt.title(f"{prediction} ({confidence:.2f}%)")
        plt.axis('off')
        plt.savefig(save_graph_path)
        plt.close()

        # Tumor Region Mask
        plt.figure(figsize=(6, 6))
        plt.imshow(img, cmap='gray')
        plt.imshow(mask, cmap='Reds', alpha=0.5)
        plt.title("Tumor Region Highlight")
        plt.axis('off')
        plt.savefig(graph_mask_path)
        plt.close()

        # Supernode Graph
        patch_size = 4
        num_patches = IMG_SIZE // patch_size
        G2 = nx.grid_2d_graph(num_patches, num_patches)
        pos2 = {(i, j): (j, -i) for i in range(num_patches) for j in range(num_patches)}
        color_map2 = []
        for i in range(num_patches):
            for j in range(num_patches):
                block = img[i*patch_size:(i+1)*patch_size, j*patch_size:(j+1)*patch_size]
                avg = np.mean(block)
                color_map2.append(avg)

        plt.figure(figsize=(6, 6))
        nx.draw(G2, pos2, node_color=color_map2, node_size=600, cmap='plasma', with_labels=False)
        plt.title("Supernode Graph (Patch Intensity)")
        plt.axis('off')
        plt.savefig(supernode_path)
        plt.close()

    return f"{prediction} ({confidence:.2f}%)", graph_img_filename, os.path.basename(graph_mask_path), os.path.basename(supernode_path)

if __name__ == "__main__":
    dataset_graphs, dataset_labels = load_dataset()
    if not dataset_graphs:
        print("No data found.")
        sys.exit(1)
    model = GAT(IN_CHANNELS, HIDDEN_CHANNELS, OUT_CHANNELS, GAT_HEADS)
    train_model(model, dataset_graphs, dataset_labels, EPOCHS)
    evaluate_model(model, dataset_graphs, dataset_labels)
