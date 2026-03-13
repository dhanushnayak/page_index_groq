# LinkedIn Ad Document

## Post Title
Build Smarter PDF Workflows with LLMs

## Primary LinkedIn Post
Working with PDFs in LLM apps does not need to be messy.

I built a lightweight workflow that starts with a PDF, loads environment variables securely, and connects the document pipeline to a fast LLM using `Groq` and `PageIndex`.

What this setup highlights:

- Clean environment loading with `python-dotenv`
- Fast LLM initialization with `ChatGroq`
- A simple starting point for PDF-based AI workflows
- A developer-friendly structure you can extend into search, extraction, and Q&A

Core setup from the notebook:

```python
from pageindex import PageIndexClient
from dotenv import load_dotenv
load_dotenv()
```

```python
from langchain_groq import ChatGroq

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.0)
```

```python
import os

pdf_data = "data\\Deep Learning with Keras.pdf"
```

If you're building document AI workflows, this is a clean foundation for indexing, querying, and scaling unstructured content.

#AI #LLM #GenerativeAI #Python #LangChain #Groq #DocumentAI #PDFProcessing #Developers

## Short Ad Copy
Turn PDFs into AI-ready workflows with `PageIndex`, `LangChain`, and `Groq`.

This notebook shows a simple, practical setup for loading environment variables, connecting an LLM, and preparing PDF data for downstream document intelligence tasks.

## CTA Options
- Want a fast starting point for document AI? Let’s connect.
- Building PDF intelligence tools? This workflow is a solid base.
- If you're exploring LLM pipelines for documents, this pattern is worth trying.

## Creative Direction
- Use a carousel with 3 slides: problem, code snippet, result
- Highlight the LLM model name and PDF workflow visually
- Keep the design technical and minimal, with code on one side and benefits on the other

## Suggested Carousel Copy
### Slide 1
From PDF to AI workflow

### Slide 2
Load env, connect model, point to document

### Slide 3
A simple foundation for document search, extraction, and Q&A

## Notes
- This document is based on the current contents of `workbook.ipynb`
- The notebook currently shows the setup stage rather than a full end-to-end indexing/query example
