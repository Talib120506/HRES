# HRES: Hallucination Risk Estimation System
*(Dual-Pipeline LLM Hallucination Detection)*

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![React](https://img.shields.io/badge/React-18-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)
![License](https://img.shields.io/badge/License-Research-red.svg)

A comprehensive, state-of-the-art dual-pipeline system for detecting Large Language Model (LLM) hallucinations by uniquely combining **Whitebox** (internal hidden-state analysis) and **Blackbox** (Natural Language Inference text verification) methodologies.

The project includes an interactive **React + FastAPI** full-stack web application, a robust model training pipeline, and a legacy Gradio interface for seamless fact-checking and model inspection.

---

## 📑 Table of Contents

1. [Project Overview](#1-project-overview)
2. [Tech Stack](#2-tech-stack)
3. [Architecture & Design](#3-architecture--design)
4. [Folder Structure](#4-folder-structure)
5. [Data Flow & Connections](#5-data-flow--connections)
6. [Models](#6-models)
7. [Backend](#7-backend)
8. [Frontend](#8-frontend)
9. [Training Pipeline](#9-training-pipeline)
10. [Tests](#10-tests)
11. [Setup & Installation](#11-setup--installation)
12. [How To Run The Project](#12-how-to-run-the-project)
13. [Configuration](#13-configuration)
14. [Resources](#14-resources)
15. [Known Issues & Limitations](#15-known-issues--limitations)
16. [Glossary](#16-glossary)
17. [How Everything Connects Together](#how-everything-connects-together)
18. [License](#license)

---

## 1. PROJECT OVERVIEW

**What does this project do?**
Large Language Models confidently generate answers that sound correct but are factually fabricated—a phenomenon known as **hallucination**. This project addresses the hallucination problem in Retrieval-Augmented Generation (RAG) and standard Q&A by aggressively cross-verifying outputs via two opposing paradigms:
1. **Inspecting the Model's Brain (Whitebox):** Capturing the actual neural uncertainty hidden in the final transformer layers before text is even generated.
2. **Fact-Checking the Output (Blackbox):** Treating the text as an empirical claim and running strict, semantic Natural Language Inference against verified source material.

**Who is it for and what is the use case?**
It is built for researchers, enterprise auditors, and AI developers who need to critically evaluate LLM outputs for grounded accuracy, especially in high-stakes domains (like technical manuals, medical, or legal text). 

**Overall Architecture**
The system is built as a **full-stack application** combined with an **offline ML training pipeline**. It features a distributed microservice-like approach with a distinct React frontend, FastAPI backend server, and pre-trained/finetuned classification models stored locally. 

> 💡 **What this means for beginners:** Think of this system as an automated lie detector for AI. Instead of just reading what the AI says, we check its internal "brain waves" (Whitebox) and double-check its words against an encyclopedia (Blackbox) to see if it's lying.

---

## 2. TECH STACK

### Backend & AI Frameworks
| Technology | Role & Purpose |
|------------|----------------|
| **Python 3.12** | Core backend language |
| **FastAPI & Uvicorn** | High-performance async RESTful API architecture |
| **PyTorch & Accelerate** | Deep learning framework used to load and run causal LLMs and embeddings |
| **Transformers (Hugging Face)** | Provides APIs to fetch and execute transformer models |
| **Sentence-Transformers & FAISS** | Dense vector embeddings and rapid similarity search (the "encyclopedia" index) |
| **Scikit-Learn & XGBoost** | Machine learning libraries used for the Whitebox PCA and Logistic Regression pipeline |
| **PyMuPDF (fitz)** | Extracting and chunking text from heavy technical PDFs |

### Frontend
| Technology | Role & Purpose |
|------------|----------------|
| **React 18 & Vite** | Component-based UI library & rapid development build tool |
| **Tailwind CSS & PostCSS** | Utility-first CSS styling for rapid, responsive UI design |
| **Axios** | Handling asynchronous API HTTP requests from UI to Backend |
| **React-Dropzone** | File drag-and-drop mechanics for PDF uploads |

> 💡 **What this means for beginners:** The "Frontend" (React) is what you see and click on in your browser. The "Backend" (FastAPI/Python) is the engine room doing all the heavy lifting and AI processing behind the scenes.

---

## 3. ARCHITECTURE & DESIGN

By aggregating techniques into a single, cohesive full-stack infrastructure, the **HRES** framework maximizes detection accuracy and minimizes false positives.

```mermaid
flowchart TD
    %% Styling Classes
    classDef frontend fill:#e1bee7,stroke:#5e35b1,stroke-width:2px,color:#000
    classDef backend fill:#e0
    f2f1,stroke:#00695c,stroke-width:2px,color:#000
    classDef whitebox fill:#ffccbc,stroke:#e65100,stroke-width:2px,color:#000
    classDef blackbox fill:#bbdefb,stroke:#1565c0,stroke-width:2px,color:#000
    classDef verdict fill:#ffecb3,stroke:#ff8f00,stroke-width:2px,color:#000
    classDef training fill:#f5f5f5,stroke:#616161,stroke-width:2px,color:#000
    classDef correct fill:#c8e6c9,stroke:#2e7d32,stroke-width:2px,color:#000
    classDef hallucinated fill:#ffcdd2,stroke:#c62828,stroke-width:2px,color:#000

    %% User Entry
    User([User Submits PDF + Q&A])

    %% Frontend Swimlane
    subgraph Frontend [Frontend Layer - React]
        direction TB
        App[LandingPage → AppPage]:::frontend
        Tabs[UploadTab / PreloadedTab]:::frontend
        VC[VerdictCard.jsx\nRenders JSON Payload]:::frontend
    end

    %% Backend Swimlane
    subgraph API [API Layer - FastAPI / Uvicorn]
        direction TB
        GetPDFs[GET /api/preloaded-pdfs\nReturns 17 indexed PDFs]:::backend
        PostPredict[POST /api/predict\nmultipart/form-data ≤50MB]:::backend
        ModelLoader[Singleton Lazy-Loading\nmodel_loader.py]:::backend
    end

    %% Whitebox Swimlane
    subgraph Whitebox [Whitebox Pipeline - Internal State]
        direction TB
        LLM[LLM Forward Pass\nTinyLlama / Gemma-2-2b-it\nNote: Requires >4GB VRAM]:::whitebox
        Extract[Intercept Hidden States\n2304-D Vector]:::whitebox
        PCA[PCA Dimensionality Reduction\nmodels/scaler/\n150-D Scaled Vector]:::whitebox
        LogReg[Logistic Regression Classifier\nmodels/best_model_final.pkl]:::whitebox
        WBOut[Output: CORRECT / HALLUCINATED]:::whitebox
    end

    %% Blackbox Swimlane
    subgraph Blackbox [Blackbox Pipeline - NLI Fact-Checking]
        direction TB
        PDFExtract[PyMuPDF Extraction / Load FAISS\nmodels/nli_index/]:::blackbox
        Retrieve[Hybrid Retrieval\nFAISS Dense + BM25 Sparse\n384-D Embeddings]:::blackbox
        Rerank[Cross-Encoder Re-Ranking\nTop-5 Context Sentences]:::blackbox
        Hypo[Hypothesis Formation\nContext + Answer]:::blackbox
        DeBERTa[Domain-Finetuned DeBERTa NLI\nmodels/nli_finetuned/]:::blackbox
        BBOut[Output: GROUNDED / UNCERTAIN / HALLUCINATION]:::blackbox
    end

    %% Verdict Swimlane
    subgraph Verdict [Combined Verdict Logic Engine]
        direction TB
        Engine{Decision Matrix}:::verdict
        V_Cor[CORRECT]:::correct
        V_Unc[UNCERTAIN]:::verdict
        V_Hal[HALLUCINATED]:::hallucinated
    end
    
    %% Training Swimlane
    subgraph Training [Offline Training Pipeline]
        direction TB
        TRaw[data/raw/ Q&A]:::training
        TBuild[build_dataset_final.py\nExtract hidden states]:::training
        TFeat[data/processed/\nhallucination_features.csv]:::training
        TShuf[shuffle.py\nEliminate bias]:::training
        TTrain[train2.py Grid Search\n200 configs -> models/best_model_final.pkl]:::training
        TNli[finetune_nli.py\nContrastive learning -> models/nli_finetuned/]:::training
        TAudit[nli_audit_pipeline.py\n<4% False Positives\nOutputs to wb_results/]:::training
    end

    %% CONNECTIONS
    User --> App
    App --> Tabs
    Tabs -.-> GetPDFs
    Tabs -- "Sends Question, Answer, PDF" --> PostPredict
    PostPredict --> ModelLoader
    ModelLoader --> LLM
    ModelLoader --> PDFExtract

    %% Whitebox Flow
    LLM --> Extract
    Extract --> PCA
    PCA --> LogReg
    LogReg --> WBOut

    %% Blackbox Flow
    PDFExtract --> Retrieve
    Retrieve --> Rerank
    Rerank --> Hypo
    Hypo --> DeBERTa
    DeBERTa --> BBOut

    %% Verdict Flow
    WBOut --> Engine
    BBOut --> Engine
    
    Engine -- "WB=CORRECT + BB=GROUNDED" --> V_Cor
    Engine -- "Mixed Signals or WB=CORRECT + BB=HALLUCINATION" --> V_Unc
    Engine -- "WB=HALLUCINATED + BB=HALLUCINATION" --> V_Hal

    V_Cor --> VC
    V_Unc --> VC
    V_Hal --> VC

    %% Training flow internal
    TRaw --> TBuild --> TFeat --> TShuf --> TTrain
    TRaw --> TNli
    TTrain -. "Outputs to wb_results/" .-> TAudit
    TNli -.-> TAudit

    %% Click Directives
    click VC "#" "Renders JSON Response"
    click LogReg "#" "Scikit-Learn Classifier"
    click DeBERTa "#" "Transformer NLI"
    click Engine "#" "Merges Outputs"
```

### Combined Verdict Logic
| Whitebox says   | Blackbox says     | Combined Verdict |
|-----------------|-------------------|------------------|
| CORRECT         | GROUNDED          | **CORRECT**      |
| HALLUCINATED    | HALLUCINATION     | **HALLUCINATED** |
| HALLUCINATED    | GROUNDED/NEUTRAL  | **UNCERTAIN**    |
| CORRECT         | HALLUCINATION     | **UNCERTAIN**    |
| Mixed           | Mixed             | **UNCERTAIN**    |

> 💡 **What this means for beginners:** If both pipelines agree the AI is right, it passes. If both agree it's making things up, it fails. If they conflict, the system flags it as "UNCERTAIN" so humans know to double-check.

---

## 4. FOLDER STRUCTURE

Here is a breakdown of every folder and its exact purpose:

*   **Architecture_Design&Working/**: Documentation folder. Contains high-level project architectural notes (FULLSTACK_ARCHITECTURE.md), setup guides (QUICKSTART.md), and complete design decisions.
*   **ackend/**: The FastAPI server.
    *   **pp/**: Core logic (routes, services like detection.py and model_loader.py, and utilities like pdf_utils.py). Connects the API to the AI models.
    *   
un.py: Entry point for booting the backend server.
*   **rontend/**: The React UI.
    *   **src/**: Houses all UI components, routing pages, application state App.jsx, API logic services/, and local CSS (index.css).
*   **data/**: Training data pipeline.
    *   **
aw/**: Unprocessed files and QA samples.
    *   **processed/**: Cleaned, extracted feature matrices (like PCA-reduced hidden states).
    *   **
esults/ & 
li_audit/**: Contains execution logs, evaluation records, and performance graphs generated by testing scripts.
    *   **	raining_data/**: Human-annotated clean datasets for fine-tuning.
*   **env/**: Your localized Python Virtual Environment (created during setup) containing installed libraries.
*   **models/**: Weights and cached components.
    *   **TinyLlama/, gemma-2-2b-it/**: Local open-weights causal LLMs used for the Whitebox pass.
    *   **
li_finetuned/, 
li_index/**: The fine-tuned DeBERTa model and pre-compiled FAISS vector indexes (so the system doesn't have to re-read common PDFs).
    *   est_model_final.pkl, scaler/: Pickle files preserving the mathematical state of our Whitebox regressor and PCA transformer.
*   **
esources/**: Storage.
    *   **pdfs/**: Includes 17 pre-indexed PDF instruction manuals used for testing (Tesla, Apple Watch, etc.).
*   **src/**: Legacy core files. Includes pp.py for an older Gradio UI, downloading weights (download_model.py), and system verifiers (check.py).
*   **	ests/**: Unit and integration testing suites to validate endpoints.
*   **	raining/**: ML engineering scripts.
    *   uild_dataset_final.py: Extracts LLM neural representations.
    *   inetune_nli.py: Custom-trains the DeBERTa model entirely.
    *   	une_threshold.py, evaluate_blackbox.py, etc.
*   **wb_results/**: Output directory for visualizations. Holds Whitebox metric graphs like 
oc_curve.png and confusion_matrix.png.

> 💡 **What this means for beginners:** Folders act like specialized departments. rontend is the storefront, ackend is the reception desk, models is the brain, data is the training gym, and 	raining is where the gym instructors live.

---

## 5. DATA FLOW & CONNECTIONS

How data travels end-to-end:
1. **User Interaction**: The user opens the frontend and uploads a PDF and pastes a generated Answer and Question into the form.
2. **Frontend to Backend**: React uses Axios to package the files/text as multipart/form-data and hits the backend endpoint POST /api/predict.
3. **Backend Routing**: FastAPI intercepts the payload. The PDF is dumped into a temporary file. 
4. **Parallel Processing**: 
    - **Whitebox pipeline** (whitebox_predict()): The LLM (e.g. TinyLlama) runs a "mock" inference on the question/answer combination. We intercept its 2304-D hidden state vector, shrink it to 150-D via a loaded PCA (models/scaler/), and feed it to a Logistic Regressor (models/best_model_final.pkl).
    - **Blackbox pipeline** (lackbox_predict()): The PDF is processed using pdf_utils.py and converted to vectors (or retrieved from models/nli_index/). We pull the top 5 sentences that match the query and compare them against the user's Answer using our custom NLI module (models/nli_finetuned/).
5. **Response Delivery**: The output probabilities and verdict strings are packaged as JSON and fired back to the React UI, which maps the response to colorful Verdict Cards.
6. **Training Loop**: For developers doing ML adjustments, raw data (data/raw) is processed by 	raining/build_dataset_final.py into data/processed, classified by 	raining/train2.py, and results drop into wb_results/.

---

## 6. MODELS

| Model Group | Source | Input | Output | Purpose/Use |
|-------------|--------|-------|--------|-------------|
| **Causal LLMs** | TinyLlama / Gemma-2 | Raw Query/Answer Text | 2304-D Hidden State Float Vector | Serves as the internal mathematical "brain" we scan to detect confidence/uncertainty. |
| **Embedder** | BAAI/bge-small-en | PDF Sentences | 384-D Vector | Converts text into math coordinates to find similar sentences. |
| **Cross-Encoder / NLI** | nli-deberta-v3 (Fine-tuned) | Context + Hypothesis | Class Logic [Entailment/ Contradiction] | Decides if the Answer is factually supported by the Context text. |
| **Whitebox Regressor** | Scikit-Learn Logistic Regression | 150-D PCA Scaled Vector | Binary Classification [0, 1] | Translates LLM confusion vectors into a flat "Correct vs Hallucinated" score. |

**Training & Saving:**
- Whitebox regression metrics are saved via joblib into .pkl (Pickle) format for rapid deployment without retaining memory overhead.
- Fine-tuned transformer weights (DeBERTa) are stored in Safetensor format via HuggingFace's standard serialization (.safetensors, config.json).

> 💡 **What this means for beginners:** These models are essentially different "experts." One expert converts text to numbers, one compares factuality, and one detects internal confusion. They work together.

---

## 7. BACKEND

- **Framework:** FastAPI
- **File Location:** ackend/app/
- **Execution:** Uvicorn (ASGI)

### API Endpoints

| Method | Path | Input Form | Output | Description |
|--------|------|------------|--------|-------------|
| GET | /api/preloaded-pdfs | None | JSON Array | Returns a strict subset catalog of PDFs located in the 
esources/pdfs local disk cache. |
| POST | /api/predict | multipart/form-data (file, preloaded_pdf, question, answer) | JSON PredictResponse | Core business logic triggering both white/blackbox parallel pathways. Validates 50MB file restrictions. |

**Business Logic & Loading:**
To prevent memory bloat, models are restricted strictly via **Singleton lazy-loading** (services/model_loader.py), which means the 2-6GB logic models are *only* cast into PyTorch/VRAM memory the instant the *first* predict request triggers them.
No Authentication/Authorization flows are enabled by default (runs fully local/trusted).

---

## 8. FRONTEND

- **Framework:** React 18, utilizing Vite for stateful hot-reloading (rontend/)
- **Pages & Components:**
  - LandingPage.jsx: Top-level introduction logic and calls-to-action.
  - AppPage.jsx: The foundational controller logic bridging the components together.
  - TabContainer.jsx / PreloadedTab / UploadTab: Manages the dynamic UI state toggling.
  - VerdictCard.jsx: Color-coded conditionally styled results display block.
- **State Management & Comms:** 
  Utilizes standard React Hook topologies (useState, useEffect). Communication triggers strictly via asynchronous promises built on top of the .axios custom-fetcher located in services/api.js.

---

## 9. TRAINING PIPELINE

Designed for complete modular reproduction:
1. **Dataset prep:** data/raw/ Q&A pairs are injected into 	raining/build_dataset_final.py. The LLMs evaluate the pairs, and we extract numeric uncertainties dumping into data/processed/hallucination_features.csv.
2. **Shuffling:** 	raining/shuffle.py eliminates sequential ordering bias across the dataset matrices to prevent classifier over-training.
3. **Whitebox Classification Grid Search:** 	raining/train2.py iterates over XGBoost, SVMs, KNN, and Logistic Regressions—locating the highest linear boundaries out of 200 configs, caching the supreme winner inside models/best_model_final.pkl. Outputs are tracked inside wb_results/.
4. **Blackbox Optimization:** 	raining/finetune_nli.py employs contrastive learning specifically targeting strict domain-shift text, correcting jargon confusion by aligning [premise] and [hypothesis] on verified PDF ground truths.

> 💡 **What this means for beginners:** We generated thousands of examples of AI lying and telling the truth. We mathematically fed those patterns into our local regressors so the system "learns" what a lie looks like.

---

## 10. TESTS

The system is equipped to run internal unit and pipeline evaluations:
- **Location:** 	ests/ directory.
- **Auditing Pipelines:** 	raining/nli_audit_pipeline.py serves as a comprehensive system integrity tester against randomized splits, dynamically outputting statistical confusion matrices into data/results/nli_audit/ ensuring NLI threshold overlaps retain < 4.0% false-positive ceilings.

*Current Test Coverage limits target backend predictive endpoints and integration stability.*

---

## 11. SETUP & INSTALLATION

*For complete beginners:*

**Prerequisites:** 
You need Python installed (3.12 recommended), Node.js (v16+), and ideally an NVIDIA GPU.

**Step 1. Clone the project**
`ash
git clone <repository_url>
cd "Hallucination test"
`

**Step 2. Set up your Python sandbox (Virtual Environment)**
`ash
python -m venv env
# Turn it on (Windows):
.\env\Scripts\Activate.ps1
# Turn it on (Mac/Linux):
source env/bin/activate
`

**Step 3. Install AI Brain Dependencies**
It is VITAL you install the specifically required PyTorch for your graphics card (e.g. CUDA 12.4).
`ash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt 
cd backend
pip install -r requirements.txt
cd ..
`

**Step 4. Fetch the Local Models**
Downloads initial language models inside your machine so data stays private:
`ash
python src/download_model.py
`

**Step 5. Setup the Frontend**
`ash
cd frontend
npm install
cd ..
`

---

## 12. HOW TO RUN THE PROJECT

To spin up the cohesive application, you run two distinct terminals.

**Terminal 1 (The Backend):**
`ash
cd backend
python run.py
`
*(This starts API reception at http://localhost:8000)*

**Terminal 2 (The Frontend UI):**
`ash
cd frontend
npm run dev
`
*(This starts the React browser interface at http://localhost:5173)*

*Alternatively for Windows Users:* Double-click start.bat if configured in your desktop.

---

## 13. CONFIGURATION

| Component | File Path | Detail / Description |
|-----------|-----------|----------------------|
| **Vite Port Target** | rontend/vite.config.js | Dictates port binding configurations for UI scaling. |
| **Tailwind Styles** | rontend/tailwind.config.js | Custom UI palettes, breakpoint scaling, plugin injections. |
| **Python Root** | ackend/requirements.txt | Frozen backend dependency versions for stable compilation. |
| *(TBD/Implicit)* | .env.example | Root API HTTP tracking parameters (VITE_API_URL defaults to http://localhost:8000). |

---

## 14. RESOURCES

- **
esources/pdfs/**: Contains 17 out-of-the-box pre-indexed manuals to serve as test subjects for retrieval evaluation, including highly specific architectural booklets (Bosch Ovens, Dyson manuals, DJ Mavic spec sheets). Utilizing these bypasses initial heavy FAISS computation loops.

---

## 15. KNOWN ISSUES & LIMITATIONS

- **Resource Ceilings (OOM Crashes):** Running simultaneous dense vector processing alongside massive casual LLM instantiation requires >4GB VRAM. If your physical GPU limits are exceeded, you may experience Memory Outage disconnections. (Mitigate by forcing CPU fallbacks or altering specific PyTorch precision metrics).
- **Dense Alphanumeric Extractions:** Extreme alphanumeric codes in legacy-scanned PDFs can still slightly inhibit perfect lexical matching prior to BM25 intersection.

---

## 16. GLOSSARY

- **Hallucination:** When an AI confidently invents an answer that is technically or factually incorrect.
- **Whitebox:** Examining the literal internal computational architecture (numbers/math layers) of the AI to determine its true confidence matrix.
- **Blackbox:** Examining only the final textual words the AI outputs, completely blind to its internal processing.
- **NLI (Natural Language Inference):** The semantic process of computing if Sentence B (a generated answer) correctly overlaps with Sentence A (the grounded truth/document).
- **RAG (Retrieval-Augmented Generation):** Giving a PDF or database to an AI so that it searches for truth before blindly writing text.
- **FAISS / Embeddings:** A lightning-fast process that converts paragraphs into numerical geometric arrays, allowing algorithms to locate mathematically similar concepts rapidly.

---

## How Everything Connects Together

When an AI tries to generate a sentence, it goes forward through mathematical neural steps. The **Whitebox** system (	raining/build_dataset_final.py & est_model_final.pkl) catches those final mathematical computations *right before* the system selects words, filtering them into 150 unique coordinates, plotting them directly onto a generated boundary line to define "Confusion" or "Security". 

Simultaneously, the **Blackbox** system sweeps over your uploaded technical PDF and grabs the five most relevant context sentences. It squashes those sentences into a Hypothesis alongside the AI's generated textual answer, passing it to our heavily reprogrammed NLI checkpoint (models/nli_finetuned).

The **FastAPI backend** (ackend/app/api/) acts as the conductor, managing the heavy parallel PyTorch execution sequences safely and ferrying the JSON verdict results straight into our custom **React Frontend** (rontend/src/) for dynamic presentation on your local browser. It is a completely comprehensive, entirely localized solution that fact-checks artificial intelligence!

---

## License

This project's infrastructure and unique logic configurations are intended for research, auditing, and educational LLM interpretability purposes. 

**Model licenses:**
- Model weight usage is bound by HuggingFace restrictions. Specifically, Google's Gemma models enforce the [Apache 2.0 / Gemma License](https://huggingface.co/google/gemma-2-2b-it) policies. 
- BAAI and DeBERTa weights conform to their specific open-source Hugging Face organizational licensing.