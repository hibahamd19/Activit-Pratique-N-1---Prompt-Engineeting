# TP1: Prompt Engineering for Multi-Agent Systems

## Overview
This project is a Jupyter notebook-based tutorial and implementation exploring **Prompt Engineering techniques for Multi-Agent AI Systems**. The notebook `TP1.ipynb` covers fundamental concepts, practical examples, and evaluation of prompting strategies using LangChain, OpenAI models, and Hugging Face datasets.

Key topics include:
- **Tokenization** with Tiktoken (cl100k_base / o200k_base)
- **Prompting Techniques**:
  - Zero-shot prompting
  - Few-shot prompting
  - Chain-of-Thought (CoT) prompting
- **Multimodal LLMs** (GPT-4o):
  - Image description
  - Image generation (DALL-E integration)
- **Use Case: Sentiment Analysis** on IMDB movie reviews:
  - Aspect-based sentiment (screen, keyboard, pad)
  - Zero-shot, Few-shot, CoT evaluation using F1-score
  - Dataset loading from Hugging Face (`imdb`)

The notebook includes interactive demos, code snippets, and evaluation on hold-out data.

![Notebook Preview](image.png)

## Features
- Interactive Jupyter notebook with executable code
- Integration with OpenAI API (GPT-4o, GPT-5.2 previews)
- Sentiment analysis pipeline with scikit-learn metrics
- Multimodal capabilities (text + image)
- Few-shot example generation and prompt templating
- Visualization of dataset distributions (histograms)

## Prerequisites
- Python 3.10+ (`.python-version` specifies version)
- Jupyter Lab / VSCode with Jupyter extension
- OpenAI API key (load via `.env`: `OPENAI_API_KEY=sk-...`)

## Setup
1. **Clone/Navigate to project**:
   ```
   cd "c:/projets Agentic AI/tp1"
   ```

2. **Install dependencies** (using uv for fast resolution):
   ```
   uv sync
   ```
   This installs from `pyproject.toml` and `uv.lock`.

3. **Load environment**:
   - Create `.env` file with your OpenAI key:
     ```
     OPENAI_API_KEY=your_key_here
     ```
   - In notebook: `load_dotenv(override=True)`

## Running the Project
1. Open `TP1.ipynb` in Jupyter/VSCode.
2. Execute cells sequentially:
   - Tokenization and basic prompting (early cells)
   - Multimodal demos (image.png used)
   - Sentiment analysis pipeline (downloads IMDB dataset)
3. Key sections:
   - **Tokenizer**: `tiktoken.encoding_for_model("gpt-4o")`
   - **Prompts**: Zero-shot, Few-shot, CoT on sentiment
   - **Evaluation**: F1-score on gold examples from IMDB train split

Example command to launch Jupyter:
```
uv run jupyter lab TP1.ipynb
```

## Dependencies
Managed via `uv` (`pyproject.toml`):
```
langchain_openai
langchain
python-dotenv
tiktoken
datasets
pandas
scikit-learn
tqdm
matplotlib
session_info
IPython
numpy
```

## Project Structure
```
tp1/
├── TP1.ipynb          # Main notebook
├── image.png          # Multimodal demo image
├── pyproject.toml     # Dependencies
├── uv.lock            # Lockfile
├── .gitignore         # Git ignores
├── .python-version    # Python version
└── README.md          # This file
```

## Usage Examples
### Sentiment Analysis Prompt (Few-shot)
```python
few_shot_prompt = create_prompt(system_message, examples, user_message_template)
response = llm.invoke(few_shot_prompt)
```

### Multimodal Image Description
```python
resp5 = llm5.invoke([
    HumanMessage(content=[
        {"type": "text", "text": "Qu'est ce que tu vois dans cette image"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img}"}}
    ])
])
```

## Evaluation Results
- **Zero-shot**: Baseline performance
- **Few-shot**: Improved with examples
- **CoT**: Best with step-by-step reasoning
- Metrics: F1-score on 20 gold examples from IMDB

## Contributing
1. Fork the repo
2. Install dev deps: `uv sync --dev`
3. Add notebook cells or Python modules
4. Update README
5. Commit & PR

## License
MIT License (or specify as needed).

## Author
Created for Agentic AI coursework.

---

**Happy Prompting! 🚀**

