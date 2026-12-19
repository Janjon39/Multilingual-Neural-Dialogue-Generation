# Multilingual Neural Dialogue Generation

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)
![NLP](https://img.shields.io/badge/NLP-Dialogue%20Generation-green)
![Gradio](https://img.shields.io/badge/Gradio-Interactive%20Demo-yellow)
![Languages](https://img.shields.io/badge/Languages-English%20%7C%20Arabic-purple)

## 📌 Project Overview

This project presents a multilingual neural dialogue generation system designed to generate empathetic and contextually relevant responses in both English and Arabic.

The project investigates and compares three different deep learning architectures, ranging from recurrent neural networks to pretrained multilingual language models.

An interactive Gradio application allows users to communicate with the trained models and compare their generated responses.

## 🎯 Project Objectives

- Develop a bilingual dialogue generation system supporting English and Arabic.
- Generate empathetic and context-aware responses.
- Implement and compare three neural network architectures.
- Investigate different text generation and decoding strategies.
- Evaluate model performance using lexical and semantic metrics.
- Provide an interactive interface for model comparison.

## 👥 Team Members

| Name | Student ID |
|---|---|
| Jana Kareem | 2305283 |
| Aya Aziz | 2305282 |
| Salma Hasanen | 2305509 |
| Jana Hosam | 2305233 |
| Ahmed Tarek | 2305234 |

## 🧠 Model Architectures

### 1. GRU Seq2Seq with Bahdanau Attention

A recurrent encoder-decoder architecture that uses Gated Recurrent Units and an attention mechanism to generate context-aware responses.

![GRU Architecture](outputs/figures/arch_gru.png)

### 2. Transformer from Scratch

A Transformer-based encoder-decoder model implemented and trained from scratch using multi-head attention and positional encoding.

![Transformer Architecture](outputs/figures/arch_transformer.png)

### 3. Fine-tuned mT5-small

A pretrained multilingual text-to-text Transformer fine-tuned for empathetic dialogue generation in English and Arabic.

![mT5 Architecture](outputs/figures/arch_mt5.png)

## 📊 Datasets

The project uses two dialogue datasets:

- **EmpatheticDialogues:** English conversations grounded in emotional situations.
- **Arabic Empathetic Conversations:** Arabic conversations designed for empathetic response generation.

### Dataset Distribution

| Dataset Split | Samples |
|---|---:|
| Training | 61,422 |
| Validation | 9,275 |
| Testing | 8,811 |
| **Total** | **79,508** |

### Data Preprocessing

The preprocessing pipeline includes text cleaning, dataset preparation, tokenization, sequence processing, and multilingual vocabulary construction.

## ⚙️ Decoding Strategies

The following decoding strategies are investigated:

- **Greedy Decoding:** Selects the most probable token at each generation step.
- **Beam Search:** Explores multiple candidate sequences to improve response generation.
- **Nucleus Sampling:** Samples tokens from a dynamically selected probability distribution to improve response diversity.

## 📈 Experimental Results

| Metric | GRU | Transformer | mT5 |
|---|---:|---:|---:|
| BLEU | 2.73 | 2.58 | **2.95** |
| chrF | 12.86 | 13.08 | **13.27** |
| Semantic Similarity | 0.325 | 0.296 | **0.349** |
| Context Similarity | 0.240 | 0.213 | **0.298** |
| Distinct-2 | 0.090 | 0.043 | **0.124** |
| Same-Language Rate | 100% | 100% | 100% |
| Training Time | 52 min | **26 min** | 108 min |
| Parameters | 6.3M | 30.3M | 300M |

The reported results indicate that fine-tuned mT5 achieved the highest scores across the listed lexical, semantic, contextual, and diversity metrics, while the Transformer from scratch required the shortest training time.

The GRU architecture provides a more lightweight alternative with significantly fewer parameters.

### Model Performance Comparison

![Model Comparison](outputs/figures/comparison_beam.png)

### Training and Validation Loss

![Training Loss](outputs/figures/loss_curves_all.png)

### Diversity and Relevance

![Diversity and Relevance](outputs/figures/diversity_vs_relevance.png)

## 📂 Project Structure

```text
Multilingual-Neural-Dialogue-Generation/
│
├── app/
│   └── app.py
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing_tokenization.ipynb
│   ├── 03_model1_gru_seq2seq.ipynb
│   ├── 04_model2_transformer_scratch.ipynb
│   ├── 05_model3_mt5_finetune.ipynb
│   ├── 06_evaluation_comparison.ipynb
│   └── src/
│
├── src/
│   └── dialogue/
│       ├── models/
│       ├── data.py
│       ├── decoding.py
│       ├── experiment.py
│       ├── inference.py
│       ├── metrics.py
│       ├── tokenizer.py
│       └── training.py
│
├── outputs/
│   ├── figures/
│   ├── generations/
│   ├── human_eval/
│   ├── runs/
│   └── tokenizer/
│
├── tools/
├── requirements.txt
├── requirements-lock.txt
├── .gitignore
└── README.md
```

## 🛠️ Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- SentencePiece
- Gradio
- NumPy
- Pandas
- Matplotlib
- Jupyter Notebook
- NVIDIA CUDA

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Janjon39/Multilingual-Neural-Dialogue-Generation.git
cd Multilingual-Neural-Dialogue-Generation
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

A CUDA-compatible PyTorch installation is recommended for GPU acceleration.

### 4. Prepare Model Checkpoints

The trained model checkpoints are not included in the Git repository because of their large file sizes.

The application requires the trained checkpoints to be available in the following structure:

```text
outputs/
├── checkpoints/
│   ├── gru_final/
│   │   └── best.pt
│   ├── transformer_final/
│   │   └── best.pt
│   └── mt5_final/
│       └── best/
│           ├── model.safetensors
│           ├── config.json
│           └── tokenizer files
│
└── tokenizer/
    ├── spm_joint16k.model
    └── spm_joint16k.vocab
```

### Download Trained Models

The trained checkpoints are available in the GitHub Release.

[Download Trained Models (1.28 GB)](https://github.com/Janjon39/Multilingual-Neural-Dialogue-Generation/releases/download/v1.0.0/trained_models.zip)

Extract the downloaded ZIP file inside the `outputs/` directory.

Make sure the extracted checkpoints are located at `outputs/checkpoints/`.
Raw and processed datasets are also excluded from the repository. Dataset preparation is documented in the project notebooks.

### 5. Run the Application

After installing the dependencies and preparing the required model checkpoints:

```bash
python app/app.py
```

Open the local address displayed in the terminal, typically:

```text
http://127.0.0.1:7860
```

## 💬 Interactive Application

The Gradio interface is designed to support:

- English and Arabic dialogue generation.
- Selection between the three trained models.
- Different decoding strategies.
- Comparison of generated responses.
- Interactive experimentation with emotional and conversational inputs.

### Example Input

```text
I feel sad today and I don't know why.
```

### Example GRU Response

```text
I'm sorry to hear that. What happened?
```

## 📓 Experiment Notebooks

| Notebook | Description |
|---|---|
| 01 | Dataset exploration and analysis |
| 02 | Data preprocessing and tokenization |
| 03 | GRU Seq2Seq model training |
| 04 | Transformer model training |
| 05 | mT5 fine-tuning |
| 06 | Model evaluation and comparison |

## 🔮 Future Improvements

- Expand multilingual dataset coverage.
- Improve emotional understanding and response relevance.
- Investigate additional pretrained language models.
- Extend human evaluation of generated responses.
- Improve inference efficiency.
- Deploy the application as an online interactive demonstration.

## 📚 Acknowledgments

This project builds upon research in natural language processing, empathetic dialogue generation, sequence-to-sequence learning, attention mechanisms, and multilingual pretrained language models.

## 🎓 Academic Project

Developed as an academic Natural Language Processing project exploring multilingual empathetic dialogue generation and comparative deep learning architectures.

---

**Multilingual Neural Dialogue Generation | English & Arabic NLP**