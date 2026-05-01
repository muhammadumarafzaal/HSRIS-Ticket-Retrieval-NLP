# HSRIS — Hybrid Semantic Retrieval & Intelligence System

**HSRIS** is a high-performance customer support ticket retrieval and classification system built from first principles. It leverages a hybrid approach combining traditional sparse keyword matching (TF-IDF) with modern dense semantic embeddings (GloVe), optimized for dual-GPU environments.

Developed by **M.Umar Afzaal**.

---

## 🚀 Key Features

- **Custom Categorical Encoders**: Implementation of Label and One-Hot encoders from scratch, avoiding dependency on scikit-learn.
- **Sparse TF-IDF Representation**: A custom TF-IDF vectorizer that utilizes **PyTorch Sparse COO tensors**, reducing memory consumption by over 95% compared to dense matrices.
- **Dense Semantic Layer**: Integration of **GloVe 300D embeddings** with TF-IDF weighted averaging to capture deep contextual meaning in support tickets.
- **Hybrid Retrieval Engine**: A blended search logic that combines sparse and dense similarity scores for superior retrieval accuracy.
- **GPU Accelerated**: Optimized for Dual Tesla T4 GPUs using `torch.nn.DataParallel`, achieving throughput of over 700+ queries per second.
- **Interactive Gradio Dashboard**: A user-friendly web interface to test retrieval performance and visualize channel comparisons in real-time.

---

## 🛠️ Architecture Overview

The system is structured into six modular components:

1.  **Categorical Foundation**: Built-in encoders for priority and channel features.
2.  **Sparse Vectorization**: Memory-efficient n-gram extraction and TF-IDF calculation using PyTorch.
3.  **Semantic Embeddings**: Neural embedding layer using pre-trained GloVe vectors.
4.  **Hybrid Search Logic**: Cosine similarity computation via matrix multiplication on GPU.
5.  **Interactive UI**: Gradio-based dashboard for live demonstration.
6.  **Evaluation Framework**: Precision@5 metrics and qualitative channel analysis.

---

## 📊 Performance & Evaluation

The system was evaluated on a dataset of ~8,500 customer support tickets:

- **Sparsity**: 98.00% (Sparse tensors saved ~160MB of RAM).
- **Throughput**: ~742 Queries/Sec (at batch size 100).
- **Precision@5**: Average of **0.3920** for ticket type matching.
- **Qualitative Edge**: Semantic search (GloVe) significantly outperforms pure keyword search in cases where intent matters more than specific word overlap.

---

## 💻 Tech Stack

- **Core**: Python, NumPy, Pandas
- **Deep Learning**: PyTorch (Tensors, nn.Module, DataParallel)
- **NLP**: GloVe 6B 300D, N-grams
- **UI**: Gradio
- **Platform**: Kaggle (Dual T4 GPUs)

---

## 👤 Author

**M.Umar Afzaal**  
*Computer Science Student | NLP & Data Science Enthusiast*

---

## 📄 License

This project is part of a Data Science assignment. See the notebook for full implementation details.
