from flask import Flask, request, render_template_string, url_for
from werkzeug.utils import secure_filename
import os
from classifier import train_and_load_model, classify_image

UPLOAD_FOLDER = 'static/uploads'
GRAPH_FOLDER = 'static/graphs'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(GRAPH_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['GRAPH_FOLDER'] = GRAPH_FOLDER

model, label_map = train_and_load_model()

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Brain Tumor Detection</title>
    <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@400;600&display=swap" rel="stylesheet">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; font-family: 'Poppins', sans-serif; }
        body {
            background: linear-gradient(to right, #6dd5ed, #2193b0);
            min-height: 100vh;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 30px;
        }
        .container {
            background: #fff;
            padding: 40px 50px;
            border-radius: 20px;
            box-shadow: 0 10px 40px rgba(0, 0, 0, 0.3);
            width: 100%;
            max-width: 1000px;
            text-align: center;
        }
        h2 { color: #333; font-size: 28px; margin-bottom: 30px; }
        form {
            display: flex;
            flex-direction: column;
            gap: 20px;
            align-items: center;
        }
        #drop-area {
            border: 2px dashed #ccc;
            border-radius: 10px;
            padding: 40px;
            background: #f9f9f9;
            width: 100%;
            transition: 0.3s ease;
        }
        #drop-area.highlight {
            border-color: #2193b0;
            background: #e1f5fe;
        }
        #drop-area p {
            margin-bottom: 10px;
            color: #777;
        }
        #file-name {
            color: #333;
            margin-top: 10px;
        }
        input[type="file"] {
            display: none;
        }
        button {
            background: #2193b0;
            color: white;
            padding: 12px 25px;
            font-size: 16px;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            transition: background 0.3s ease;
        }
        button:hover { background: #176e87; }
        h3 { margin-top: 30px; font-size: 22px; color: #111; }
        .result-section {
            display: flex;
            justify-content: center;
            gap: 30px;
            margin-top: 30px;
            flex-wrap: wrap;
        }
        .image-box {
            display: flex;
            flex-direction: column;
            align-items: center;
        }
        .image-box img {
            width: 280px;
            border-radius: 12px;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.2);
            margin-top: 10px;
        }
        .image-box span {
            font-size: 16px;
            margin-top: 10px;
            color: #555;
        }
    </style>
</head>
<body>
    <div class="container">
        <h2>🧠 Brain Tumor Classification</h2>

        {% if not prediction %}
        <form method="POST" enctype="multipart/form-data" id="upload-form">
            <div id="drop-area">
                <p>📤 Drag & Drop an image here</p>
                <p>or</p>
                <button type="button" onclick="fileElem.click()">Browse File</button>
                <input type="file" name="image" id="fileElem" accept="image/*" required>
                <p id="file-name"></p>
            </div>
            <button type="submit" id="submitBtn" style="display: none;">🔍 Predict Tumor</button>
        </form>
        {% endif %}

        {% if prediction %}
            <h3>Prediction: <strong>{{ prediction }}</strong></h3>
            <div class="result-section">
                <div class="image-box">
                    <span>📤 Uploaded Image</span>
                    <img src="{{ url_for('static', filename='uploads/' + uploaded_image) }}">
                </div>
                <div class="image-box">
                    <span>📈 Pixel-wise Graph</span>
                    <img src="{{ url_for('static', filename='graphs/' + graph_image) }}">
                </div>
                <div class="image-box">
                    <span>🩻 Tumor Mask</span>
                    <img src="{{ url_for('static', filename='graphs/' + mask_image) }}">
                </div>
                <div class="image-box">
                    <span>🧠 Supernode Graph</span>
                    <img src="{{ url_for('static', filename='graphs/' + supernode_image) }}">
                </div>
            </div>
            <br><br>
            <form method="GET">
                <button type="submit">🧪 Classify Another Image</button>
            </form>
        {% endif %}
    </div>

<script>
    const dropArea = document.getElementById('drop-area');
    const form = document.getElementById('upload-form');
    const fileInput = document.getElementById('fileElem');
    const submitBtn = document.getElementById('submitBtn');
    const fileNameDisplay = document.getElementById('file-name');

    ['dragenter', 'dragover'].forEach(event => {
        dropArea.addEventListener(event, e => {
            e.preventDefault();
            e.stopPropagation();
            dropArea.classList.add('highlight');
        });
    });

    ['dragleave', 'drop'].forEach(event => {
        dropArea.addEventListener(event, e => {
            e.preventDefault();
            e.stopPropagation();
            dropArea.classList.remove('highlight');
        });
    });

    dropArea.addEventListener('drop', e => {
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            fileInput.files = files;
            fileNameDisplay.textContent = "📁 " + files[0].name;
            submitBtn.style.display = "inline-block";
        }
    });

    fileInput.addEventListener('change', () => {
        if (fileInput.files.length > 0) {
            fileNameDisplay.textContent = "📁 " + fileInput.files[0].name;
            submitBtn.style.display = "inline-block";
        }
    });
</script>
</body>
</html>
"""


@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    graph_image = None
    mask_image = None
    supernode_image = None
    uploaded_image = None

    if request.method == 'POST':
        image = request.files['image']
        if image:
            filename = secure_filename(image.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            image.save(filepath)
            uploaded_image = filename

            graph_filename = f"graph_{filename}.png"
            graph_path = os.path.join(app.config['GRAPH_FOLDER'], graph_filename)

            prediction, graph_image, mask_image, supernode_image = classify_image(filepath, model, label_map, save_graph_path=graph_path)

    return render_template_string(
        HTML_TEMPLATE,
        prediction=prediction,
        graph_image=graph_image,
        mask_image=mask_image,
        supernode_image=supernode_image,
        uploaded_image=uploaded_image
    )

if __name__ == '__main__':
    app.run(debug=True)
