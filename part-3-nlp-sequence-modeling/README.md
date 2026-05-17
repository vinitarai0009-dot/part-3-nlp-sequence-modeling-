# Part 3: NLP Sequence Modeling & Comparative Pipeline

An end-to-end Natural Language Processing (NLP) framework that compares traditional statistical text vectorization against deep sequence learning architectures.

---

## 📂 Repository Structure
```text
part-3-nlp-sequence-modeling/
│
├── README.md                   # Project documentation
├── notebook.ipynb              # Tokenization, modeling, and evaluation notebook
├── requirements.txt            # Project dependencies
└── results/
    ├── model_evaluation.csv    # TF-IDF baseline performance metrics
    └── sample_predictions.txt  # Inferred text labels out of the pipeline
```

---

## 🛠️ Tasks Implementation Overview

### Task 1 & 2: Data Insights & Normalization
* **Text Preprocessing**: Applied string case normalization (lowercasing), isolated and stripped out formatting punctuation tokens via Regular Expressions (`re`), tokenized character sequences, and padded sequences uniformly to the 95th percentile word length to ensure consistent matrix dimensions.
* **Why Vectorization is Mandatory**: Machine Learning systems are numerical calculators that optimize parameter weights using linear algebra matrices. They cannot read or differentiate raw characters. Text must be converted into numerical vectors so the model can compute mathematical distances and optimize its internal weights.

### Task 3 & 4: Baseline Strategy
* **Approach**: Built a statistical TF-IDF Vectorizer (Top 2,500 features) linked to a regularized Multi-Class Logistic Regression pipeline. Results are automatically tracked inside `results/model_evaluation.csv`.

### Task 5: Deep Sequence Model Architecture
The custom **LSTM Neural Model** processes inputs through the following layers:
1. **Input Token Sequence**: Accepts padded integer sequences mapping tokens chronologically.
2. **Embedding Layer**: Projects sparse integer words into a continuous 64-dimensional dense vector space where similar terms sit closer together.
3. **Recurrent LSTM Layer**: Uses 64 cell memory units with a 20% dropout rate to parse temporal structural flow without suffering from vanishing gradients.
4. **Dense Layer Head**: A 32-neuron hidden connection layer using ReLU activations to handle complex feature combinations.
5. **Output Layer**: Employs a Softmax function to calculate distinct probability scores across class distributions.
6. **Optimization Framework**: Tracked using **Sparse Categorical Crossentropy** loss alongside an **Adam** weight optimizer.

---

## 🧠 Task 6: Attention & Transformer Reflection

* **RNN Limitations**: Standard RNNs struggle with long text because gradients shrink exponentially during backpropagation (**Vanishing Gradient Problem**). This causes the network to forget information from the beginning of long sentences.
* **The LSTM Solution**: LSTMs introduce a continuous **Cell State** managed by selective **Input, Forget, and Output Gates**. These gates allow the network to store or drop information dynamically, keeping long-term context intact.
* **Attention Benefits**: Instead of compressing a whole sentence into one fixed vector, Attention allows the model to look back at the most relevant words in the input text exactly when needed.
* **Transformers & Modern GenAI**: Transformers replace recurrent steps with **Self-Attention**, enabling the network to process entire paragraphs **simultaneously**. This parallelism makes it possible to train modern large-scale language models efficiently.

