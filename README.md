**Brain Tumor Detection using GAT**

This project uses Graph Attention Networks (GAT) to classify brain MRI images as "tumor" or "no_tumor". It converts images into pixel-level graphs, performs graph-based learning, and visualizes:

--> Tumor region highlights
--> Pixel-wise graphs
--> Supernode graphs (patch-wise)

A simple Flask web interface allows uploading MRI images and getting predictions with graph-based visual explanations.

**Project Structure**

.
├── app.py → Flask web server
├── classifier.py → GAT model, dataset loading, graph conversion, training & prediction
├── static/
│ ├── uploads/ → Stores uploaded images
│ └── graphs/ → Stores graph visualizations
├── trained_gat_model.pth → Saved GAT model (auto-created after training)

Setup Instructions

**Clone or Download**

git clone https://github.com/your_username/brain-tumor-gat.git
cd brain-tumor-gat

**Create Virtual Environment (Optional but Recommended)**

python -m venv venv
venv\Scripts\activate (On Windows)
source venv/bin/activate (On Linux/Mac)

**Install Dependencies**

pip install torch torchvision torchaudio
pip install torch-geometric
pip install flask matplotlib seaborn opencv-python tqdm networkx

**Dataset Folder**

Update the path in classifier.py if needed:
C:\Users\akhil_w6w08s5\OneDrive\Desktop\finalllllllllllllllllllll bio\brain

Your dataset should look like:

brain/
├── tumor/
│ ├── img1.jpg
│ ├── img2.jpg
│ └── ...
├── no_tumor/
│ ├── img1.jpg
│ ├── img2.jpg
│ └── ...

**Running the Web App**

To start the server, run:
python app.py

Open your browser and go to:
http://127.0.0.1:5000/

**Web Interface Features**

--> Drag & Drop or Browse to upload MRI image

--> Get:
    -> Prediction with confidence  
    -> Uploaded image preview
    -> Pixel-wise graph visualization
    -> Tumor region mask
    -> Supernode graph (patch-wise)

**Model Info**

--> Architecture: 2-layer GAT using PyTorch Geometric
--> Graph: Each pixel is a node; 8-neighbor edges
--> Training: Performed on first run if no saved model
--> Evaluation: Confusion matrix and ROC curve auto-generated

**Outputs (in root folder)**

--> confusion_matrix.png
--> roc_curve.png

**Core Functions**
--> image_to_graph(): Converts image to graph
--> train_model(): Trains GAT model
--> classify_image(): Predicts and generates graph + mask + supernode visuals

**Future Improvements**

--> Add multi-class tumor classification
--> Combine with DNA sequence graph data
--> Visualize GAT attention weights

<img width="980" height="906" alt="image" src="https://github.com/user-attachments/assets/88ed0cdd-1cd0-42af-8948-337cbe165ef9" />
