# BharatLens — Setup Guide

## Requirements

- Python 3.10+
- Node.js 18+
- Expo Go (Android)
- OpenAI API key
- Tesseract OCR

---

## 1. Get OpenAI API Key

Go to: https://platform.openai.com/api-keys  
Create a key and copy it.

---

## 2. Install Tesseract OCR

### Windows:

Download and install: https://github.com/UB-Mannheim/tesseract/wiki  
Enable "Add to PATH"

### Mac:

brew install tesseract

### Linux:

sudo apt install tesseract-ocr

---

## 3. Setup and Run

```bash
git clone <your-repo-url>
cd bharatlens

cd backend
python -m venv venv

# Activate
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

pip install -r requirements.txt

cp .env.example .env

Add your API key in .env:

OPENAI_API_KEY=your_key_here

Run backend:

python main.py
cd ../mobile
npm install

Update backend URL in api.js:

const BASE_URL = "http://YOUR_IP:8000";

Run app:

npx expo start

Scan QR using Expo Go.

Test
Open app
Scan medicine label
View Hindi/Telugu output
Hear audio
Notes
Phone and computer must be on same WiFi
Do not upload API key to GitHub
Pipeline

OCR → OpenAI → Hindi/Telugu output → Speech



```
