# 🦠 Automated Microbial Colony Counting

An AI-powered application for automatically detecting and counting microbial colonies in Petri dish images using computer vision and deep learning. The system eliminates manual counting errors, improves accuracy, and significantly reduces the time required for microbiological analysis.

---

## 📌 Overview

Manual microbial colony counting is a time-consuming and error-prone process commonly performed in microbiology laboratories. This project automates the entire process by analyzing Petri dish images and detecting individual colonies using a trained YOLOv8 segmentation model.

The application processes uploaded images, identifies microbial colonies, counts them accurately, and displays the annotated output along with the total colony count.

---

## ✨ Features

* Automatic microbial colony detection
* Colony counting using AI
* YOLOv8 Segmentation model
* Image preprocessing
* Detection confidence filtering
* Annotated output images
* Batch image processing support
* CSV export of counting results
* User-friendly Flask web interface

---

## 🛠️ Technology Stack

### Programming Language

* Python 3.x

### Framework

* Flask

### Deep Learning

* YOLOv8 (Ultralytics)

### Computer Vision

* OpenCV
* NumPy

### Data Processing

* Pandas

### Visualization

* Matplotlib

### Machine Learning Libraries

* PyTorch
* Ultralytics

---

## 📂 Project Structure

```text
Automated-Microbial-Counting/
│
├── app.py                  # Flask application
├── model/
│   └── best.pt             # Trained YOLOv8 model
├── uploads/                # Uploaded images
├── outputs/                # Detection results
├── static/
│   ├── css/
│   └── images/
├── templates/
│   ├── index.html
│   └── result.html
├── utils/
│   ├── predictor.py
│   └── image_processing.py
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/Automated-Microbial-Counting.git
cd Automated-Microbial-Counting
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Project

Start the Flask server:

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

---

## 🚀 How It Works

1. Upload a Petri dish image.
2. The image is preprocessed.
3. The YOLOv8 segmentation model detects microbial colonies.
4. Each detected colony is counted.
5. An annotated image is generated.
6. The total colony count is displayed.
7. Results can be saved for future analysis.

---

## 📊 Sample Workflow

```text
Input Image
      │
      ▼
Image Preprocessing
      │
      ▼
YOLOv8 Segmentation Model
      │
      ▼
Colony Detection
      │
      ▼
Colony Counting
      │
      ▼
Annotated Output Image
      │
      ▼
Final Count & CSV Export
```

---

## 📸 Expected Output

The application provides:

* Original uploaded image
* Detected colonies highlighted with segmentation masks or bounding boxes
* Total colony count
* Confidence score for detections
* Annotated output image
* CSV file containing colony count results (optional)

---

## 🎯 Applications

* Microbiology laboratories
* Medical diagnostics
* Pharmaceutical research
* Food safety testing
* Environmental monitoring
* Academic research
* Biotechnology laboratories

---

## 📈 Future Enhancements

* Real-time webcam-based colony counting
* Multi-class microbial colony classification
* Cloud deployment
* Mobile application support
* Automated report generation
* Improved detection for overlapping colonies
* Integration with laboratory information management systems (LIMS)

---

## 🤝 Contributing

Contributions are welcome!

1. Fork the repository.
2. Create a feature branch.
3. Commit your changes.
4. Push to your branch.
5. Open a Pull Request.

---

## 📄 License

This project is licensed under the MIT License.

---

## 👨‍💻 Author

**Abhishek L.**

Bachelor of Engineering (Computer Science and Engineering)

R V Institute of Technology and Management, Bengaluru

---

## ⭐ Acknowledgements

* Ultralytics YOLOv8
* OpenCV
* PyTorch
* Flask
* Python Open Source Community
