# A Modern Cascaded Framework for Expressive Multimodal Speech Translation

### Academic Context

This repository contains the complete source code for the **Modern Cascaded Framework (MCF)**, a multimodal speech translation system developed as the primary technological artefact for a Master's thesis at the University of Nottingham.

- **Thesis Title:** *Identity-Preserved Multimodal Speech Translation: A Validated Modular Framework for Preserving Vocal Characteristics and Emotional Congruence Across Languages*
- **Author:** Robert Mills

This code is provided for the purposes of academic review, reproducibility, and future research. It includes the full implementation of the backend application, the containerised CosyVoice 2 microservice, the frontend user interface, and all associated evaluation scripts. For a detailed explanation of the system's architecture, methodology, and experimental results, please refer to the full dissertation text.

---

## ✨ Core Features

- **🎭 Vocal Identity Preservation:** Utilises zero-shot voice cloning via CosyVoice 2 to ensure the translated speech sounds like the original speaker.
- **😊 Emotional Congruence:** Aims to maintain the emotional prosody (tone, pitch, rhythm) of the original speech in the translated output.
- **🎬 Audio-Visual Coherence:** Generates accurate lip-synchronisation for video content using Wav2Lip, matching the new translated audio track.
- **🌍 Multilingual Support:** Built on the powerful NLLB-200 model, capable of translating between hundreds of languages.

## 🏛️ Technical Architecture

This project is built using a **hybrid architecture** that combines a main backend application with a containerised microservice, designed for stability and scalability. A central **Flask application** serves as the primary orchestrator and directly integrates several of the core AI models.

The pipeline consists of four primary AI models:

1.  **Automatic Speech Recognition (ASR)**
    - **Model:** OpenAI Whisper
    - **Implementation:** Integrated as a direct library dependency.
2.  **Neural Machine Translation (NMT)**
    - **Model:** Meta NLLB-200
    - **Implementation:** Integrated as a direct library dependency.
3.  **Expressive Text-to-Speech (TTS)**
    - **Model:** Alibaba CosyVoice 2
    - **Implementation:** Encapsulated in a dedicated, containerised FastAPI microservice to manage its unique dependencies and isolate its resource-intensive processing.
4.  **Lip-Synchronisation**
    - **Model:** Wav2Lip
    - **Implementation:** Integrated as a direct subprocess.

## 🚀 Running the Project

This project is composed of a frontend application and a hybrid backend. The backend requires a Conda environment named `speech_env` as detailed in the project setup.

### 1. Backend Setup

First, start the containerised CosyVoice 2 microservice.

- **Navigate to the `Docker` directory:**
  ```bash
  cd Backend/Docker

Build and run the service using Docker Compose:
docker-compose up -d --build cosyvoice

Next, start the main backend application.
Navigate to the Backend directory:
cd Backend

Activate the correct Conda environment:
conda activate speech_env

Run the main Flask application:
python app.py

The backend will now be running on http://localhost:5001.

### 2. Frontend Setup

Navigate to the Frontend directory:
cd Frontend

Install dependencies:
npm install

Start the development server:
npm start

The frontend application will now be accessible at http://localhost:3000.

📄 Licence and Permissions

All code within this repository is the intellectual property of the author, Robert Mills, developed as part of a Master's thesis at the University of Nottingham.
This code is not released under an open-source license. All rights are reserved.
Usage, distribution, modification, or commercial use of this code is strictly prohibited without the express written permission of the author. For all academic, research, or commercial licensing enquiries, please contact the author directly.
The underlying AI models used within this project (Whisper, NLLB, CosyVoice 2, Wav2Lip) are subject to their own individual licences.

👨‍💻 Author

Robert Mills - GitHub




