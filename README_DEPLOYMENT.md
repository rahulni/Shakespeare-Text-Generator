# Shakespeare Text Generator - Deployment Guide

## 🚀 Quick Start

### 1. Save Your Trained Model

After training completes in your notebook, run:

```python
import torch
torch.save(model.state_dict(), 'shakespeare_gpt.pt')
```

Or use the provided script:
```bash
python save_model.py
```

### 2. Test Locally

```bash
pip install -r requirements.txt
python app.py
```

The app will open at `http://localhost:7860`

### 3. Deploy to Hugging Face Spaces

#### Option A: Using the Web Interface

1. Go to https://huggingface.co/spaces
2. Click "Create new Space"
3. Choose:
   - **Name**: `shakespeare-text-generator` (or your choice)
   - **License**: MIT
   - **SDK**: Gradio
   - **Hardware**: CPU Basic (free) or GPU if available
4. Upload files:
   - `app.py`
   - `requirements.txt`
   - `shakespeare_gpt.pt` (your trained model)
5. Wait for build to complete
6. Your app is live! 🎉

#### Option B: Using Git

```bash
# Clone your space
git clone https://huggingface.co/spaces/YOUR_USERNAME/shakespeare-text-generator
cd shakespeare-text-generator

# Copy files
cp app.py requirements.txt shakespeare_gpt.pt ./

# Commit and push
git add .
git commit -m "Initial commit"
git push
```

## 📁 Required Files

- ✅ `app.py` - Main Gradio application
- ✅ `requirements.txt` - Python dependencies
- ✅ `shakespeare_gpt.pt` - Your trained model checkpoint (~500MB)
- ⚠️ `README.md` - Optional: Description for your Space

## 🔧 Customization

### Update Model Path in app.py

Find this line in `app.py`:
```python
# model.load_state_dict(torch.load('shakespeare_gpt.pt', map_location=device))
```

Uncomment it after uploading your model:
```python
model.load_state_dict(torch.load('shakespeare_gpt.pt', map_location=device))
```

### Adjust Default Parameters

In `app.py`, modify the default values:
```python
temperature_slider = gr.Slider(
    minimum=0.1,
    maximum=1.5,
    value=0.8,  # <-- Change this
    ...
)
```

## 🎨 Features

- **Interactive UI**: Clean, Shakespeare-themed interface
- **Adjustable Parameters**: Temperature, Top-K, Max Length
- **Multiple Samples**: Generate up to 3 variations at once
- **Example Prompts**: Pre-loaded famous Shakespeare quotes
- **Copy Button**: Easy copying of generated text

## 💡 Tips for Users

Add these to your Space's README:

```markdown
### How to Use

1. Enter a prompt (try starting with a Shakespeare quote)
2. Adjust settings:
   - **Temperature**: 0.5-0.7 for coherent text, 0.9-1.2 for creative
   - **Max Length**: 50-150 tokens recommended
   - **Top-K**: 40-50 for balanced results
3. Click "Generate" and enjoy!

### Best Prompts

- Famous quotes: "To be or not to be"
- Character names: "Romeo, Romeo"
- Scene setters: "Once upon a midnight dreary"
```

## 🐛 Troubleshooting

### Model Not Loading
- Ensure `shakespeare_gpt.pt` is in the same directory as `app.py`
- Check file size (should be ~500MB for 124M model)
- Verify the model was saved correctly

### Out of Memory
- Use CPU instead of GPU for inference
- Reduce `max_length` default value
- Limit `num_samples` to 1

### Slow Generation
- This is normal on CPU (2-5 seconds per generation)
- Consider upgrading to GPU hardware on HF Spaces
- Reduce `max_length` for faster results

## 📊 Model Info

- **Architecture**: GPT-2 (124M parameters)
- **Training Data**: Shakespeare's complete works
- **Final Loss**: 0.095
- **Training Steps**: 7,000
- **Vocabulary**: GPT-2 BPE (50,257 tokens)

## 🔗 Useful Links

- [Hugging Face Spaces Docs](https://huggingface.co/docs/hub/spaces)
- [Gradio Documentation](https://gradio.app/docs/)
- [Example Spaces](https://huggingface.co/spaces)

## 📝 License

MIT License - Feel free to use and modify!

---

**Created with ❤️ using PyTorch and Gradio**
