# 🧑‍💻 DNN Face Detection (OpenCV + SSD)

This project detects faces in images or webcam video using a high-accuracy Deep Neural Network (SSD) model from OpenCV's DNN module. It's much more robust than classical Haar cascades and works well on a wide variety of images, lighting, and face positions.

---

## 🚀 Features

- Detects faces in **image files** and **live webcam** streams
- Uses modern **SSD deep learning model** (not classical Haar cascades)
- Shows each face with a bounding box and confidence score
- Easy-to-use, single-file script
- Cross-platform (Windows, macOS, Linux)

---

## 🛠 Requirements

- Python 3.x
- OpenCV (cv2)
- NumPy
`pip install opencv-python numpy`

---

## 📦 Model Files Needed

You **must** download two files before running this script:

1. **Model weights:**  
   `res10_300x300_ssd_iter_140000_fp16.caffemodel`  
   [Download SAFE alternate: HuggingFace mirror  
   https://huggingface.co/Durraiya/res10_300x300_ssd_iter_140000_fp16.caffemodel](https://huggingface.co/Durraiya/res10_300x300_ssd_iter_140000_fp16.caffemodel)

2. **Model config:**  
   `deploy.prototxt`  
   [Download from OpenCV's official repo  
   https://github.com/opencv/opencv/blob/master/samples/dnn/face_detector/deploy.prototxt](https://github.com/opencv/opencv/blob/master/samples/dnn/face_detector/deploy.prototxt)

**Save both files** in the same directory as `face.py`.

---

## ▶️ How to Use

1. Run the script: `python face.py`
2. Choose:
- `1` — Input the path to an image file (e.g. `test.jpg`)
- `2` — Detect faces in real time via webcam (press _q_ to quit live video)

3. Faces will be shown in a window with rectangles and confidence scores!

---

## 💡 Troubleshooting

- If you get `Can't open "deploy.prototxt"` **or** `caffemodel can't be found`, double check file names and that they're in the script folder.
- If you need to use a different model path, edit the variables at the top of `face.py`:
MODEL_FILE = 'res10_300x300_ssd_iter_140000_fp16.caffemodel'
CONFIG_FILE = 'deploy.prototxt'

---

## 📜 License

MIT — free to use & share.

---

**For modern, robust face detection in Python — just plug and play!**
