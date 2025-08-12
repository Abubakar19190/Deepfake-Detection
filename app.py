import os
import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, request, render_template, redirect
from werkzeug.utils import secure_filename

# Initialize Flask app
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads/'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load the deepfake detection model
MODEL_PATH = "D:/Huzaifa's Project/deepfake_detection_model (1).keras"
model = tf.keras.models.load_model(MODEL_PATH)

# Video processing parameters
FRAME_SIZE = (128, 128)
FRAME_COUNT = 30  # Number of frames to extract per video

# Function to extract frames from video
def extract_frames(video_path, frame_size=(128, 128), frame_count=10):
    cap = cv2.VideoCapture(video_path)
    frames = []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(total_frames // frame_count, 1)
    
    for i in range(frame_count):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i * step)
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, frame_size)
        frames.append(frame)
    cap.release()
    
    if len(frames) == frame_count:
        return np.array(frames, dtype=np.float32) / 255.0  # Normalize
    return None

# Route for the homepage
@app.route('/')
def home():
    return """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Deepfake Detection System</title>
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css">
    <style>
        :root {
            --primary-color: #6366f1;
            --secondary-color: #4f46e5;
            --bg-dark: #0f172a;
            --bg-card: #1e293b;
            --text-light: #f8fafc;
            --text-gray: #cbd5e1;
        }
        
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
            transition: all 0.3s ease;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: var(--bg-dark);
            color: var(--text-light);
            line-height: 1.6;
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            align-items: center;
        }
        
        .container {
            width: 100%;
            max-width: 850px;
            margin: 40px auto;
            padding: 0 20px;
        }
        
        .header {
            text-align: center;
            margin-bottom: 50px;
            animation: fadeInDown 1s ease-out;
        }
        
        .header h1 {
            font-size: 2.5rem;
            margin-bottom: 5px;
            background: linear-gradient(135deg, var(--primary-color), #a855f7);
            -webkit-background-clip: text;
            background-clip: text;
            color: transparent;
            font-weight: 800;
        }
        
        .header p {
            color: var(--text-gray);
            font-size: 1.1rem;
            max-width: 700px;
            margin: 0 auto;
        }
        
        .card {
            background: var(--bg-card);
            border-radius: 16px;
            padding: 40px;
            box-shadow: 0 10px 25px rgba(0, 0, 0, 0.3);
            margin-bottom: 30px;
            position: relative;
            overflow: hidden;
            animation: fadeInUp 1s ease-out;
        }
        
        .card::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 4px;
            background: linear-gradient(90deg, var(--primary-color), #a855f7);
        }
        
        .card-title {
            font-size: 1.5rem;
            font-weight: 700;
            margin-bottom: 25px;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        
        .card-title i {
            color: var(--primary-color);
            font-size: 1.8rem;
        }
        
        .features {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 25px;
            margin: 30px 0;
        }
        
        .feature {
            background: rgba(255, 255, 255, 0.05);
            border-radius: 12px;
            padding: 20px;
            text-align: center;
            transition: transform 0.3s ease;
        }
        
        .feature:hover {
            transform: translateY(-5px);
            background: rgba(255, 255, 255, 0.08);
        }
        
        .feature i {
            font-size: 2rem;
            color: var(--primary-color);
            margin-bottom: 15px;
        }
        
        .feature h3 {
            font-size: 1.1rem;
            margin-bottom: 10px;
        }
        
        .feature p {
            color: var(--text-gray);
            font-size: 0.9rem;
        }
        
        .upload-area {
            border: 2px dashed rgba(255, 255, 255, 0.2);
            border-radius: 12px;
            padding: 40px 20px;
            text-align: center;
            cursor: pointer;
            margin: 30px 0;
            position: relative;
            transition: all 0.3s ease;
        }
        
        .upload-area:hover {
            border-color: var(--primary-color);
            background: rgba(99, 102, 241, 0.05);
        }
        
        .upload-icon {
            font-size: 4rem;
            color: var(--primary-color);
            margin-bottom: 20px;
            display: block;
        }
        
        .upload-text {
            font-size: 1.2rem;
            font-weight: 600;
            margin-bottom: 10px;
        }
        
        .upload-hint {
            color: var(--text-gray);
            font-size: 0.9rem;
            margin-bottom: 20px;
        }
        
        input[type="file"] {
            display: none;
        }
        
        .btn {
            background: linear-gradient(135deg, var(--primary-color), var(--secondary-color));
            color: white;
            border: none;
            padding: 14px 30px;
            border-radius: 8px;
            font-size: 1rem;
            font-weight: 600;
            cursor: pointer;
            display: inline-block;
            transition: all 0.3s ease;
            text-align: center;
            box-shadow: 0 4px 12px rgba(99, 102, 241, 0.3);
        }
        
        .btn:hover {
            transform: translateY(-3px);
            box-shadow: 0 6px 16px rgba(99, 102, 241, 0.4);
        }
        
        .btn:active {
            transform: translateY(0);
        }
        
        .btn i {
            margin-right: 8px;
        }
        
        .footer {
            text-align: center;
            padding: 20px;
            color: var(--text-gray);
            font-size: 0.9rem;
            margin-top: auto;
        }
        
        @keyframes fadeInDown {
            from {
                opacity: 0;
                transform: translateY(-20px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        
        @keyframes fadeInUp {
            from {
                opacity: 0;
                transform: translateY(20px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        
        @keyframes pulse {
            0% {
                transform: scale(1);
            }
            50% {
                transform: scale(1.05);
            }
            100% {
                transform: scale(1);
            }
        }
        
        /* Loader animation */
        .loader {
            display: none;
            margin: 20px auto;
            text-align: center;
        }
        
        .loader-text {
            margin-top: 10px;
            color: var(--text-gray);
        }
        
        .spinner {
            width: 40px;
            height: 40px;
            border: 3px solid rgba(99, 102, 241, 0.3);
            border-radius: 50%;
            border-top-color: var(--primary-color);
            animation: spin 1s infinite ease-in-out;
            margin: 0 auto;
        }
        
        @keyframes spin {
            0% {
                transform: rotate(0deg);
            }
            100% {
                transform: rotate(360deg);
            }
        }
        
        /* File name display and video preview */
        .file-selected {
            display: none;
            margin: 15px 0;
            padding: 10px;
            background: rgba(255, 255, 255, 0.1);
            border-radius: 8px;
            align-items: flex-start;
            justify-content: space-between;
        }
        
        .file-name {
            display: flex;
            align-items: center;
            gap: 10px;
        }
        
        .file-name i {
            color: var(--primary-color);
        }
        
        .remove-file {
            background: none;
            border: none;
            color: #f43f5e;
            cursor: pointer;
            font-size: 1rem;
        }
        
        .remove-file:hover {
            color: #e11d48;
        }
        
        /* Video preview */
        .video-preview-container {
            display: none;
            margin: 20px 0;
            width: 100%;
            border-radius: 12px;
            overflow: hidden;
            background: rgba(0, 0, 0, 0.2);
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
        }
        
        .video-preview {
            width: 100%;
            max-height: 300px;
            object-fit: contain;
            background: #000;
            display: block;
        }
        
        .video-info {
            display: flex;
            justify-content: space-between;
            padding: 10px 15px;
            background: rgba(0, 0, 0, 0.3);
            font-size: 0.9rem;
            color: var(--text-gray);
        }
        
        .video-info span {
            display: flex;
            align-items: center;
            gap: 5px;
        }
        
        .video-info i {
            color: var(--primary-color);
        }

        /* Adding hover class for drag and drop */
        .upload-area-hover {
            border-color: var(--primary-color) !important;
            background: rgba(99, 102, 241, 0.1) !important;
        }
    </style>
</head>
<body>
    <div class="container">
        <header class="header">
            <h1>Deepfake Detection System</h1>
            <p>Powered by advanced deep learning to analyze video content and detect manipulated media</p>
        </header>
        
        <main>
            <div class="card">
                <h2 class="card-title"><i class="fas fa-shield-alt"></i> AI-Powered Media Authentication</h2>
                <p>Our deepfake detection system uses state-of-the-art neural networks to identify manipulated videos by analyzing facial movements, inconsistencies, and digital artifacts that are typically invisible to the human eye.</p>
                
                <div class="features">
                    <div class="feature">
                        <i class="fas fa-brain"></i>
                        <h3>Deep Learning</h3>
                        <p>Trained on thousands of real and fake videos</p>
                    </div>
                    <div class="feature">
                        <i class="fas fa-clock"></i>
                        <h3>Fast Analysis</h3>
                        <p>Results in seconds</p>
                    </div>
                    <div class="feature">
                        <i class="fas fa-chart-line"></i>
                        <h3>High Accuracy</h3>
                        <p>Advanced neural networks</p>
                    </div>
                </div>
                
                <form action="/upload" method="post" enctype="multipart/form-data" id="upload-form">
                    <label for="video-upload" class="upload-area" id="upload-area">
                        <i class="fas fa-cloud-upload-alt upload-icon" id="upload-icon"></i>
                        <h3 class="upload-text">Drag & drop your video here</h3>
                        <p class="upload-hint">or click to browse files</p>
                        <input type="file" id="video-upload" name="video" accept="video/*" required>
                    </label>
                    
                    <div class="file-selected" id="file-selected">
                        <div class="file-name">
                            <i class="fas fa-film"></i>
                            <span id="file-name-text">filename.mp4</span>
                        </div>
                        <button type="button" class="remove-file" id="remove-file">
                            <i class="fas fa-times"></i>
                        </button>
                    </div>
                    
                    <div class="video-preview-container" id="video-preview-container">
                        <video class="video-preview" id="video-preview" controls></video>
                        <div class="video-info">
                            <span><i class="fas fa-info-circle"></i> <span id="video-duration">0:00</span></span>
                            <span><i class="fas fa-play"></i> Preview available</span>
                        </div>
                    </div>
                    
                    <div style="text-align: center;">
                        <button type="submit" class="btn" id="submit-btn">
                            <i class="fas fa-search"></i> Analyze Video
                        </button>
                    </div>
                    
                    <div class="loader" id="loader">
                        <div class="spinner"></div>
                        <p class="loader-text">Analyzing video... Please wait</p>
                    </div>
                </form>
            </div>
        </main>
        
        <footer class="footer">
            <p>© 2025 Deepfake Detection System | Powered by TensorFlow</p>
        </footer>
    </div>
    
    <script>
        const uploadForm = document.getElementById('upload-form');
        const fileInput = document.getElementById('video-upload');
        const uploadArea = document.getElementById('upload-area');
        const fileSelected = document.getElementById('file-selected');
        const fileNameText = document.getElementById('file-name-text');
        const removeFile = document.getElementById('remove-file');
        const submitBtn = document.getElementById('submit-btn');
        const loader = document.getElementById('loader');
        const videoPreviewContainer = document.getElementById('video-preview-container');
        const videoPreview = document.getElementById('video-preview');
        const videoDuration = document.getElementById('video-duration');
        
        // Format seconds to MM:SS format
        function formatTime(seconds) {
            const minutes = Math.floor(seconds / 60);
            const secs = Math.floor(seconds % 60);
            return `${minutes}:${secs < 10 ? '0' : ''}${secs}`;
        }
        
        // Handle file selection
        fileInput.addEventListener('change', function() {
            if (fileInput.files.length > 0) {
                const file = fileInput.files[0];
                fileNameText.textContent = file.name;
                fileSelected.style.display = 'flex';
                uploadArea.style.borderColor = 'var(--primary-color)';
                
                // Generate video preview
                if (file.type.startsWith('video/')) {
                    const videoURL = URL.createObjectURL(file);
                    videoPreview.src = videoURL;
                    videoPreviewContainer.style.display = 'block';
                    
                    // Get video duration once metadata is loaded
                    videoPreview.onloadedmetadata = function() {
                        videoDuration.textContent = formatTime(videoPreview.duration);
                    };
                }
            } else {
                fileSelected.style.display = 'none';
                videoPreviewContainer.style.display = 'none';
                uploadArea.style.borderColor = 'rgba(255, 255, 255, 0.2)';
            }
        });
        
        // Remove selected file
        removeFile.addEventListener('click', function(e) {
            e.preventDefault();
            fileInput.value = '';
            fileSelected.style.display = 'none';
            videoPreviewContainer.style.display = 'none';
            uploadArea.style.borderColor = 'rgba(255, 255, 255, 0.2)';
            
            // Revoke object URL to free memory
            if (videoPreview.src) {
                URL.revokeObjectURL(videoPreview.src);
                videoPreview.src = '';
            }
        });
        
        // Show loading animation on form submit
        uploadForm.addEventListener('submit', function() {
            submitBtn.style.display = 'none';
            loader.style.display = 'block';
        });
        
        // Fix for drag and drop functionality
        // Prevent default behavior for all drag events
        ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
            uploadArea.addEventListener(eventName, function(e) {
                e.preventDefault();
                e.stopPropagation();
            }, false);
            
            // Also prevent default on document to ensure our drop zone works properly
            document.addEventListener(eventName, function(e) {
                e.preventDefault();
                e.stopPropagation();
            }, false);
        });
        
        // Add highlighting class on drag enter and over
        ['dragenter', 'dragover'].forEach(eventName => {
            uploadArea.addEventListener(eventName, function() {
                uploadArea.classList.add('upload-area-hover');
            }, false);
        });
        
        // Remove highlighting class on drag leave and drop
        ['dragleave', 'drop'].forEach(eventName => {
            uploadArea.addEventListener(eventName, function() {
                uploadArea.classList.remove('upload-area-hover');
            }, false);
        });
        
        // Handle the file drop
        uploadArea.addEventListener('drop', function(e) {
            const dt = e.dataTransfer;
            const files = dt.files;
            
            if (files.length > 0) {
                const file = files[0];
                fileInput.files = files;
                fileNameText.textContent = file.name;
                fileSelected.style.display = 'flex';
                
                // Generate video preview for dropped file
                if (file.type.startsWith('video/')) {
                    const videoURL = URL.createObjectURL(file);
                    videoPreview.src = videoURL;
                    videoPreviewContainer.style.display = 'block';
                    
                    // Get video duration once metadata is loaded
                    videoPreview.onloadedmetadata = function() {
                        videoDuration.textContent = formatTime(videoPreview.duration);
                    };
                }
            }
        }, false);
        
        // Add hover effects for normal mouse interaction too
        uploadArea.addEventListener('mouseenter', function() {
            uploadArea.classList.add('upload-area-hover');
        });
        
        uploadArea.addEventListener('mouseleave', function() {
            uploadArea.classList.remove('upload-area-hover');
        });
    </script>
</body>
</html>
    """

# Route to handle video uploads and prediction
@app.route('/upload', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return redirect(request.url)
    
    file = request.files['video']
    if file.filename == '':
        return redirect(request.url)
    
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    
    # Process the video
    frames = extract_frames(filepath, frame_size=FRAME_SIZE, frame_count=FRAME_COUNT)
    if frames is None:
        return "Error processing video. Try another one."
    
    # Predict using the model
    frames = np.expand_dims(frames, axis=0)  # Reshape for model input
    prediction = model.predict(frames)
    
    result = "Fake" if np.argmax(prediction) == 1 else "Real"
    confidence = float(prediction[0][np.argmax(prediction)]) * 100
    
    return f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Detection Result - Deepfake Detection System</title>
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css">
    <style>
        :root {{
            --primary-color: #6366f1;
            --secondary-color: #4f46e5;
            --bg-dark: #0f172a;
            --bg-card: #1e293b;
            --text-light: #f8fafc;
            --text-gray: #cbd5e1;
            --success-color: #10b981;
            --danger-color: #ef4444;
        }}
        
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
            transition: all 0.3s ease;
        }}
        
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: var(--bg-dark);
            color: var(--text-light);
            line-height: 1.6;
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            align-items: center;
        }}
        
        .container {{
            width: 100%;
            max-width: 850px;
            margin: 40px auto;
            padding: 0 20px;
        }}
        
        .header {{
            text-align: center;
            margin-bottom: 30px;
            animation: fadeInDown 1s ease-out;
        }}
        
        .header h1 {{
            font-size: 2.5rem;
            margin-bottom: 5px;
            background: linear-gradient(135deg, var(--primary-color), #a855f7);
            -webkit-background-clip: text;
            background-clip: text;
            color: transparent;
            font-weight: 800;
        }}
        
        .card {{
            background: var(--bg-card);
            border-radius: 16px;
            padding: 40px;
            box-shadow: 0 10px 25px rgba(0, 0, 0, 0.3);
            margin-bottom: 30px;
            position: relative;
            overflow: hidden;
            animation: fadeInUp 1s ease-out;
            text-align: center;
        }}
        
        .card::before {{
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 4px;
            background: linear-gradient(90deg, var(--primary-color), #a855f7);
        }}
        
        .result-title {{
            font-size: 1.5rem;
            margin-bottom: 30px;
        }}
        
        .result-icon {{
            font-size: 5rem;
            margin-bottom: 20px;
            animation: pulse 1.5s infinite ease-in-out;
            color: {{"var(--danger-color)" if result == "Fake" else "var(--success-color)"}};
        }}
        
        .result-verdict {{
            font-size: 2.5rem;
            font-weight: 800;
            margin-bottom: 10px;
            color: {{"var(--danger-color)" if result == "Fake" else "var(--success-color)"}};
        }}
        
        .file-info {{
            background: rgba(255, 255, 255, 0.1);
            border-radius: 8px;
            padding: 15px 20px;
            margin: 30px 0;
            display: inline-flex;
            align-items: center;
            gap: 10px;
        }}
        
        .file-info i {{
            color: var(--primary-color);
        }}
        
        .confidence-meter {{
            width: 100%;
            max-width: 400px;
            margin: 25px auto;
            background: rgba(255, 255, 255, 0.1);
            height: 10px;
            border-radius: 5px;
            overflow: hidden;
            position: relative;
        }}
        
        .confidence-fill {{
            position: absolute;
            left: 0;
            top: 0;
            height: 100%;
            width: {confidence}%;
            background: {{"var(--danger-color)" if result == "Fake" else "var(--success-color)"}};
            border-radius: 5px;
            animation: fillBar 1.5s ease-out;
        }}
        
        .confidence-label {{
            margin-top: 10px;
            font-size: 0.9rem;
            color: var(--text-gray);
        }}
        
        .confidence-value {{
            font-size: 1.2rem;
            font-weight: 600;
            margin-bottom: 5px;
        }}
        
        .btn {{
            background: linear-gradient(135deg, var(--primary-color), var(--secondary-color));
            color: white;
            border: none;
            padding: 14px 30px;
            border-radius: 8px;
            font-size: 1rem;
            font-weight: 600;
            cursor: pointer;
            display: inline-block;
            transition: all 0.3s ease;
            text-align: center;
            box-shadow: 0 4px 12px rgba(99, 102, 241, 0.3);
            text-decoration: none;
            margin-top: 20px;
        }}
        
        .btn:hover {{
            transform: translateY(-3px);
            box-shadow: 0 6px 16px rgba(99, 102, 241, 0.4);
        }}
        
        .btn i {{
            margin-right: 8px;
        }}
        
        .footer {{
            text-align: center;
            padding: 20px;
            color: var(--text-gray);
            font-size: 0.9rem;
            margin-top: auto;
        }}
        
        .explanation {{
            background: rgba(0, 0, 0, 0.2);
            border-radius: 12px;
            padding: 20px;
            margin-top: 30px;
            text-align: left;
        }}
        
        .explanation h3 {{
            font-size: 1.2rem;
            margin-bottom: 15px;
            color: var(--text-light);
        }}
        
        .explanation p {{
            color: var(--text-gray);
            margin-bottom: 10px;
            font-size: 0.95rem;
        }}
        
        @keyframes fadeInDown {{
            from {{
                opacity: 0;
                transform: translateY(-20px);
            }}
            to {{
                opacity: 1;
                transform: translateY(0);
            }}
        }}
        
        @keyframes fadeInUp {{
            from {{
                opacity: 0;
                transform: translateY(20px);
            }}
            to {{
                opacity: 1;
                transform: translateY(0);
            }}
        }}
        
        @keyframes pulse {{
            0% {{
                transform: scale(1);
            }}
            50% {{
                transform: scale(1.05);
            }}
            100% {{
                transform: scale(1);
            }}
        }}
        
        @keyframes fillBar {{
            from {{
                width: 0;
            }}
            to {{
                width: {confidence}%;
            }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <header class="header">
            <h1>Deepfake Detection Result</h1>
        </header>
        
        <main>
            <div class="card">
                <i class="fas {{"fa-triangle-exclamation" if result == "Fake" else "fa-circle-check"}} result-icon"></i>
                <h2 class="result-verdict">{result} Video Detected</h2>
                
                <div class="file-info">
                    <i class="fas fa-film"></i>
                    <span>{filename}</span>
                </div>
                
                <div class="confidence-container">
                    <div class="confidence-value">Confidence: {confidence:.1f}%</div>
                    <div class="confidence-meter">
                        <div class="confidence-fill"></div>
                    </div>
                    <div class="confidence-label">Our AI model's confidence in this assessment</div>
                </div>
                
                <div class="explanation">
                    <h3>What does this mean?</h3>
                    {'<p>Our AI has identified patterns consistent with artificially manipulated media in this video. This could indicate the presence of deepfake technology that alters faces, voices, or actions.</p><p>While our system is highly accurate, we recommend human verification for important decisions based on this content.</p>' 
                    if result == "Fake" else 
                    '<p>Our AI analysis suggests this video contains authentic footage with no signs of digital manipulation that would classify it as a deepfake.</p><p>While our system is highly accurate, we recommend human verification for important decisions based on this content.</p>'}
                </div>
                
                <a href="/" class="btn">
                    <i class="fas fa-arrow-left"></i> Analyze Another Video
                </a>
            </div>
        </main>
        
        <footer class="footer">
            <p>© 2025 Deepfake Detection System | Powered by TensorFlow</p>
        </footer>
    </div>
</body>
</html>
"""


if __name__ == '__main__':
    app.run(debug=True)