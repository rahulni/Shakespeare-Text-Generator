# 🎭 Shakespeare Text Generator

A GPT-2 based language model trained on William Shakespeare's complete works to generate text in authentic Shakespearean style. This project demonstrates the power of transformer models for creative text generation.

![Shakespeare Text Generator App](C:/Users/uniya/.gemini/antigravity/brain/461cbc34-99c6-42f0-82cd-a8a62eafcb32/uploaded_image_1764613681655.png)

## 🌟 Live Demo

Try the live application on Hugging Face Spaces:
**[Shakespeare Text Generator](https://huggingface.co/spaces/Rahul2020/Shakespeare_Text_Generator)**

![HuggingFace App Interface](C:/Users/uniya/.gemini/antigravity/brain/461cbc34-99c6-42f0-82cd-a8a62eafcb32/huggingface_page_1764613773827.png)

## 📋 Overview

This project implements a GPT-2 architecture (124M parameters) trained specifically on Shakespeare's plays and sonnets. The model achieves a training loss of **0.095** and can generate coherent text in Early Modern English style.

### Key Features

- 🎯 **GPT-2 124M Architecture**: 12 layers, 12 attention heads, 768 embedding dimensions
- 📚 **Trained on Shakespeare's Complete Works**: All plays and sonnets
- 🎨 **Interactive Gradio Interface**: User-friendly web interface for text generation
- ⚡ **GPU Optimized**: Supports both CUDA and CPU inference
- 🎛️ **Customizable Generation**: Control temperature, top-k sampling, and output length
- 🚀 **Deployed on HuggingFace Spaces**: Accessible to anyone with a web browser

## 🏗️ Model Architecture

The model uses a standard GPT-2 architecture with:

- **Vocabulary Size**: 50,257 tokens (GPT-2 tokenizer)
- **Block Size**: 1024 tokens
- **Layers**: 12 transformer blocks
- **Attention Heads**: 12 heads per layer
- **Embedding Dimension**: 768
- **Total Parameters**: ~124.44M

### Architecture Components

1. **Causal Self-Attention**: Multi-head attention with causal masking
2. **Feed-Forward Networks**: MLP with GELU activation
3. **Layer Normalization**: Pre-normalization architecture
4. **Positional Embeddings**: Learned positional encodings

## 📊 Training Details

- **Dataset**: Shakespeare's complete works (~1.1MB text file)
- **Training Loss**: 0.095
- **Tokenizer**: GPT-2 BPE tokenizer (tiktoken)
- **Optimization**: AdamW optimizer with learning rate scheduling
- **Precision**: Mixed precision training (FP16) for efficiency

## 🚀 Getting Started

### Prerequisites

```bash
Python 3.8+
CUDA-capable GPU (optional, but recommended)
```

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd s12
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Requirements

```
torch>=2.0.0
gradio>=4.0.0
tiktoken>=0.5.0
```

### Running the Application

#### Local Deployment

```bash
python app.py
```

The application will start on `http://localhost:7860`

#### HuggingFace Spaces Deployment

See [README_DEPLOYMENT.md](README_DEPLOYMENT.md) for detailed deployment instructions.

## 💻 Usage

### Basic Text Generation

```python
from app import generate_shakespeare

# Generate text with default settings
output = generate_shakespeare(
    prompt="To be or not to be",
    max_length=100,
    temperature=0.8,
    top_k=50,
    num_samples=1
)
print(output)
```

### Web Interface

1. Enter your prompt in the text box
2. Adjust generation parameters (optional):
   - **Max Length**: Number of tokens to generate (20-300)
   - **Temperature**: Controls randomness (0.1-1.5)
   - **Top-K**: Number of top tokens to sample from (10-100)
   - **Number of Samples**: Generate multiple variations (1-3)
3. Click "Generate" to create Shakespearean text

### Example Prompts

Try these classic Shakespeare quotes:

- "To be or not to be"
- "What's in a name?"
- "All the world's a stage"
- "Romeo, Romeo, wherefore art thou"
- "Friends, Romans, countrymen"
- "Now is the winter of our discontent"

## 🎛️ Generation Parameters

### Temperature
- **Lower (0.5-0.7)**: More focused and coherent text
- **Medium (0.8-0.9)**: Balanced creativity and coherence
- **Higher (1.0-1.5)**: More creative and diverse outputs

### Top-K Sampling
Controls vocabulary diversity by limiting sampling to the top K most probable tokens.
- **Lower (10-30)**: More conservative word choices
- **Higher (50-100)**: More diverse vocabulary

### Max Length
Number of tokens to generate. Longer sequences may lose coherence but provide more content.

## 📁 Project Structure

```
s12/
├── app.py                          # Gradio application
├── requirements.txt                # Python dependencies
├── shakespeare_gpt_fp16.pt        # Trained model (FP16)
├── input.txt                       # Training data (Shakespeare's works)
├── train_optimized.py             # Training script
├── S13.ipynb                       # Training notebook
├── README.md                       # This file
└── README_DEPLOYMENT.md           # Deployment guide
```

## 🔧 Model Files

- **shakespeare_gpt.pt**: Full precision model (~548MB)
- **shakespeare_gpt_fp16.pt**: Half precision model (~351MB) - Used in deployment
- **shakespeare_gpt_compressed.pt**: Compressed model variant

## 📈 Performance

- **Training Loss**: 0.095
- **Inference Speed**: ~1-2 seconds per generation (GPU)
- **Model Size**: 351MB (FP16)
- **Context Window**: 1024 tokens

## 🎯 Use Cases

- Creative writing assistance
- Educational tool for studying Shakespearean language
- Text generation research
- Style transfer demonstrations
- Natural language processing education

## 💡 Tips for Best Results

1. **Start with famous quotes**: The model performs best when continuing well-known Shakespeare passages
2. **Adjust temperature**: Lower for coherent text, higher for creative variations
3. **Experiment with prompts**: Try different starting phrases to explore the model's capabilities
4. **Use multiple samples**: Generate several variations to find the best output
5. **Keep context relevant**: The model works best with prompts in Shakespearean style

## ⚠️ Limitations

- The model generates text in Early Modern English, which may be difficult to understand
- Longer generations may lose coherence
- The model may occasionally produce grammatically incorrect or nonsensical text
- Limited to the vocabulary and style present in Shakespeare's works

## 🛠️ Development

### Training the Model

```bash
python train_optimized.py
```

### Compressing the Model

```bash
python compress_model.py
```

### Saving Model Checkpoints

```bash
python save_model.py
```

## 📚 References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Original Transformer paper
- [Language Models are Unsupervised Multitask Learners](https://d4mucfpksywv.cloudfront.net/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) - GPT-2 paper
- [nanoGPT](https://github.com/karpathy/nanoGPT) - Inspiration for architecture

## 📝 License

This project is for educational purposes. Shakespeare's works are in the public domain.

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest new features
- Improve documentation
- Submit pull requests

## 👨‍💻 Author

**Rahul2020**

## 🙏 Acknowledgments

- William Shakespeare for the timeless works
- OpenAI for the GPT-2 architecture
- Hugging Face for hosting the demo
- The PyTorch team for the excellent framework

---

**Note**: This model was trained for educational purposes to demonstrate transformer-based language modeling. Generated text should not be considered authentic Shakespeare.
