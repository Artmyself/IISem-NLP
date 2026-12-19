# IISem-NLP

Assignments and exercises for the **Natural Language Processing (NLP)** course, II Semester.

**Student:** Prabhu Chaudhary

The work goes from classic text processing (POS tagging, NER, counting-based language models) through
word embeddings and recurrent networks to building the Transformer from scratch.

---

## Repository structure

```
IISem-NLP/
├── Chapter_1/      POS tagging and Named Entity Recognition (spaCy)
├── Chapter_2/      NLP fundamentals exercises (pure Python)
├── Chapter_3/      Word embeddings with Skip-gram (PyTorch)
├── Chapter_4/      Recurrent Neural Network from scratch (PyTorch)
└── Transformer/    Transformer architecture from scratch (NumPy) + written answers (PDF)
```

---

## Chapter 1 – POS Tagging and Named Entity Recognition

Text: *Nepal News – Evening Economic Brief (July 29, 2026)*, saved as `economy.txt`.
Library: **spaCy** (`en_core_web_sm`).

| File | Description |
|---|---|
| `PrabhuChaudhary_POS_01.ipynb` | Part-of-speech tagging; extracts every noun, proper noun and verb |
| `PrabhuChaudhary_POS_01.csv` | 397 extracted words with their POS tag |
| `PrabhuChaudhary_NER_02.ipynb` | Named Entity Recognition, entity counts by type, displaCy visualization |
| `PrabhuChaudhary_NER_02.csv` | 103 extracted entities with their type (ORG, MONEY, PERCENT, DATE, …) |
| `economy.txt` | Source news article |

---

## Chapter 2 – NLP Fundamentals Exercises

Each exercise is a small class-based Python solution with an objective, expected output and two test cases.
Built around the text *"I like Python, programming is fun, I like NLP"*.

| Notebook | Exercise | Concepts |
|---|---|---|
| `Exercise_prabhu_1.ipynb` | Word Frequency Counter | strings, dictionaries, term frequency |
| `Exercise_prabhu_2.ipynb` | Vocabulary Builder | unique words, sets, vocabulary size |
| `Exercise_prabhu_3.ipynb` | Word Co-occurrence Matrix | context window, co-occurrence |
| `Exercise_prabhu_4.ipynb` | Detect Data Sparsity | zero pairs, sparsity percentage |
| `Exercise_prabhu_5.ipynb` | Laplace Smoothing | zero-frequency problem, add-one smoothing |
| `Exercise_prabhu_6.ipynb` | Simple Keyboard Prediction | bigrams, next-word suggestions |
| `Exercise_prabhu_7.ipynb` | TF-IDF | TF, DF, IDF, TF-IDF |

---

## Chapter 3 – Word Embeddings with Skip-gram

Word2Vec **Skip-gram** trained in PyTorch on a small Python/NLP corpus, in two versions:

- **Part A – Skip-gram with full softmax**
- **Part B – Skip-gram with Negative Sampling (SGNS)** using the unigram^0.75 noise distribution

The embeddings are explored with cosine similarity, most-similar words and PCA plots.
Result: *python* and *java* end up as each other's nearest neighbours (cosine 0.65 with SGNS).

| File | Description |
|---|---|
| `PrabhuChaudhary_SkipGram.ipynb` | Full notebook (both parts) |
| `PrabhuChaudhary_SkipGram_embeddings.csv` | Word vectors from the softmax model (35 words × 20 dims) |
| `PrabhuChaudhary_SGNS_embeddings.csv` | Word vectors from the negative-sampling model |
| `PrabhuChaudhary_SkipGram_loss.png`, `PrabhuChaudhary_SGNS_loss.png` | Training loss curves |
| `PrabhuChaudhary_SkipGram_PCA.png`, `PrabhuChaudhary_SGNS_PCA.png` | 2-D PCA plots of the embeddings |

---

## Chapter 4 – Recurrent Neural Network from Scratch

A vanilla RNN written by hand in PyTorch, without `nn.RNN`:
$h_t = \tanh(x_t W_{xh} + h_{t-1} W_{hh} + b_h)$.

- **Part A:** one forward pass and Backpropagation Through Time (BPTT), with the gradient of every parameter
- **Part B:** check that it gives the same hidden states as PyTorch's `nn.RNN`
- **Part C:** next-number prediction (`[11, 13, 15, 17] → 19`), comparing raw vs scaled inputs (18.18 vs 18.79)
- **Part D:** sine-wave forecasting on unseen data (test MSE ≈ 0.00001)

| File | Description |
|---|---|
| `PrabhuChaudhary_RNN.ipynb` | Full notebook (Parts A–D) |
| `PrabhuChaudhary_RNN_loss.png` | Training loss: raw vs scaled numbers |
| `PrabhuChaudhary_RNN_next_number_results.csv` | Next-number predictions |
| `PrabhuChaudhary_RNN_sine_prediction.png` | Sine-wave forecast plot |
| `PrabhuChaudhary_RNN_sine_predictions.csv` | Actual vs predicted sine values |
| `PrabhuChaudhary_RNN_sine_model.pt` | Trained RNN weights |

---

## Transformer – Architecture from Scratch

Ten questions that build the Transformer step by step in **NumPy**. Each has a derivation (in the PDF) and an implementation (in the notebook).

| # | Topic |
|---|---|
| 1 | Sinusoidal positional encoding (with heatmap) |
| 2 | Scaled dot-product attention with a hand-written softmax |
| 3 | Learnable Query, Key and Value projections |
| 4 | Causal self-attention and masking |
| 5 | Cross-attention in encoder–decoder Transformers |
| 6 | Multi-head attention |
| 7 | Numerical stability and attention temperature (stable softmax) |
| 8 | Transformer encoder block (layer norm, feed-forward, residuals) |
| 9 | Transformer decoder block and complete architecture |
| 10 | Computational complexity: attention time and memory benchmark |

| File | Description |
|---|---|
| `Transformer_Assignment_Prabhu.ipynb` | Python implementations for all 10 questions |
| `Transformer-Assignment-Prabhu_Narayn-Chaudhary.pdf` | Written answers and derivations |

---

## How to run

```bash
git clone https://github.com/Artmyself/IISem-NLP.git
cd IISem-NLP

pip install numpy pandas matplotlib scikit-learn torch spacy jupyter
python -m spacy download en_core_web_sm

jupyter notebook
```

| Folder | Needs |
|---|---|
| Chapter_1 | spaCy, `en_core_web_sm`, pandas |
| Chapter_2 | Python only |
| Chapter_3 | PyTorch, scikit-learn, matplotlib, pandas |
| Chapter_4 | PyTorch, matplotlib, pandas, numpy |
| Transformer | NumPy, matplotlib |

Open the notebooks from inside their own folder so the relative file paths (for example `economy.txt`) work.
All notebooks run on a CPU; no GPU is needed.
