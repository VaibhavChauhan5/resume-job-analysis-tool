# 🧑‍💼 AI Career Mentor

An advanced AI-powered career analysis tool that leverages **LangChain RAG (Retrieval-Augmented Generation)** architecture with **vector embeddings** for intelligent resume-job matching. Built with cutting-edge technologies including **FAISS vector store**, **semantic search**, and **AWS Bedrock** for personalized career guidance.

## ✨ Features

- **🔍 RAG-Powered Resume Analysis**: Uses LangChain RAG pipeline for semantic resume-job matching
- **📊 Vector-Based Skill Gap Analysis**: FAISS vector embeddings for accurate skill comparison
- **🎯 Intelligent Resume Enhancement**: AI-generated actionable resume improvements
- **📚 Personalized Learning Plans**: 3-month roadmaps with specific courses and projects
- **🔄 Semantic Document Processing**: Advanced text chunking and similarity search
- **🖥️ Interactive UI**: User-friendly Gradio interface with dark theme
- **🤖 Multiple AI Providers**: Support for AWS Bedrock, OpenAI, and Hugging Face

## 🛠️ Advanced Technology Stack

### **Core AI Architecture:**
- **🦜 LangChain**: Orchestrates the entire RAG pipeline and AI workflow
- **📊 FAISS Vector Store**: High-performance similarity search and clustering
- **🔍 Vector Embeddings**: Semantic understanding using Titan/OpenAI embeddings
- **🧠 RAG (Retrieval-Augmented Generation)**: Context-aware AI responses

### **Document Processing:**
- **📄 PyPDF**: Advanced PDF text extraction and parsing
- **✂️ Recursive Text Splitting**: Intelligent document chunking for optimal retrieval
- **🎯 Semantic Search**: Vector similarity matching for relevant content retrieval

### **AI Models & Providers:**
- **🚀 AWS Bedrock**: Claude 3.5 Sonnet for high-quality analysis
- **💬 OpenAI**: GPT-4 integration for alternative processing
- **🤗 Hugging Face**: Open-source models for free usage

## 🤖 AI Provider Options

### **Option 1: AWS Bedrock (Default)**
- **Pros**: High-quality Claude 3.5 Sonnet model, enterprise-grade
- **Cons**: Requires AWS account and credits
- **Cost**: Pay-per-use (typically $0.003 per 1K tokens)

### **Option 2: OpenAI**
- **Pros**: GPT-4 quality, reliable API
- **Cons**: Requires OpenAI account and API key
- **Cost**: Pay-per-use (typically $0.15 per 1M tokens for GPT-4o-mini)

### **Option 3: Hugging Face (Free)**
- **Pros**: Completely free, no API keys needed
- **Cons**: Lower quality, slower processing
- **Cost**: Free (runs locally)

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- Choose your AI provider:
  - **AWS Account** with Bedrock access (recommended)
  - **OpenAI API key** (alternative)
  - **None required** for Hugging Face (free option)

### Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd "Ai Mentor"
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv .venv
   ```

3. **Activate the virtual environment**
   ```bash
   # Windows
   .\.venv\Scripts\activate
   
   # Linux/Mac
   source .venv/bin/activate
   ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

### Configuration

Choose your AI provider and configure accordingly:

#### **Option 1: AWS Bedrock (Default)**
Create a `.env` file in the project root:
```env
AI_PROVIDER=bedrock
AWS_ACCESS_KEY_ID=your_access_key_here
AWS_SECRET_ACCESS_KEY=your_secret_key_here
AWS_REGION=us-east-1
```

#### **Option 2: OpenAI**
Create a `.env` file in the project root:
```env
AI_PROVIDER=openai
OPENAI_API_KEY=your_openai_api_key_here
```

#### **Option 3: Hugging Face (Free)**
Create a `.env` file in the project root:
```env
AI_PROVIDER=huggingface
# No additional credentials needed!
# Optional: Add HF token for private models
# HUGGINGFACE_TOKEN=your_hf_token_here
```

### Running the Application

1. **Start the application**
   ```bash
   python main.py
   ```

2. **Open your browser** and navigate to the provided Gradio URL (typically `http://localhost:7860`)

## 📋 Usage

### Step 1: Upload Resume
- Click on "📄 Upload Resume (PDF)" 
- Select your resume in PDF format

### Step 2: Add Job Description
- Paste the job description in the "💼 Paste Job Description" text area
- Include the complete job posting for best results

### Step 3: Analyze
- Click the "🚀 Analyze Resume" button
- Wait for the AI to process your information

### Step 4: Review Results
- **📊 JD Analysis**: View matching skills, missing skills, and improvement suggestions
- **📝 Improved Resume**: Get bullet points to add to your resume
- **📚 Learning Plan**: Receive a structured learning roadmap

## 🏗️ RAG Architecture & Technical Implementation

### **🔄 RAG Pipeline Flow:**
```
📄 PDF Resume → 🔧 PyPDF Extraction → ✂️ Text Chunking → 
📊 Vector Embeddings → 💾 FAISS Storage → 🔍 Similarity Search → 
🧠 LLM Analysis → 📋 Structured Output
```

### **🧠 Core Components:**
- **Document Loader**: `PyPDFLoader` for robust PDF text extraction
- **Text Splitter**: `RecursiveCharacterTextSplitter` (500 chars, 50 overlap)
- **Embeddings**: `BedrockEmbeddings` (Titan) or `OpenAIEmbeddings`
- **Vector Store**: `FAISS` for high-performance similarity search
- **LLM Chain**: Custom prompt engineering with structured outputs

### **🎯 RAG Implementation:**
```python
# Vector Store Creation
vectorstore = FAISS.from_documents(chunks, embeddings)

# Semantic Retrieval
relevant_docs = vectorstore.similarity_search(job_desc, k=5)

# Context-Aware Generation
analysis = llm.invoke(f"Context: {relevant_docs}\nQuery: {job_desc}")
```

### **📊 Technical Architecture:**
- **Frontend**: Gradio with custom dark theme CSS
- **Backend**: Python with LangChain orchestration
- **AI Models**: AWS Bedrock (Claude 3.5), OpenAI (GPT-4), HuggingFace
- **Vector Database**: FAISS with cosine similarity
- **Document Processing**: Advanced PDF parsing and text chunking

### **🔧 Key RAG Components:**
- `process_resume()`: PDF parsing → text chunking → vector embeddings → FAISS storage
- `analyze_with_jd()`: Semantic search using vector similarity (k=5 retrieval)
- `jd_analyzer()`: RAG-enhanced job description analysis with context injection
- `resume_writer()`: Context-aware resume improvement suggestions
- `career_coach()`: Personalized learning plans using retrieved skill gaps

## 📦 Advanced Dependencies

### **Core RAG & AI Stack:**
```
# LangChain Framework
langchain
langchain-community
langchain-aws
langchain-openai
langchain-huggingface

# Vector Store & Embeddings
faiss-cpu
sentence-transformers

# Document Processing
pypdf

# UI & Environment
gradio
python-dotenv

# AI Provider SDKs
boto3              # AWS Bedrock
openai            # OpenAI GPT models
transformers      # Hugging Face models
torch             # Neural network backend
```

## 🔧 Configuration Options

### AWS Bedrock Models
The application uses:
- **Text Generation**: `anthropic.claude-3-5-sonnet-20240620-v1:0`
- **Embeddings**: `amazon.titan-embed-text-v1`

### Customization
You can modify the prompts in the following functions:
- `jd_analyzer()`: Customize analysis criteria
- `resume_writer()`: Adjust resume enhancement suggestions
- `career_coach()`: Modify learning plan structure

## 🚨 Troubleshooting

### Common Issues

1. **AWS Credentials Error**
   - Ensure your `.env` file has correct AWS credentials
   - Verify your AWS account has Bedrock access
   - Check if the region supports the required models

2. **PDF Reading Issues**
   - Ensure PDF is not password-protected
   - Try with a different PDF if text extraction fails

3. **Model Access Issues**
   - Verify Bedrock model access in your AWS region
   - Check if Claude 3.5 Sonnet is available in your region

### Error Messages

- `⚠️ Error: Could not load credentials`: Check your `.env` file
- `⚠️ Error: You must specify a region`: Add `AWS_REGION` to `.env`
- `ValidationError`: Usually indicates incorrect model parameters

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- AWS Bedrock for providing powerful AI models
- LangChain for the excellent framework
- Gradio for the intuitive UI components

## 📞 Support

If you encounter any issues or have questions:
1. Check the troubleshooting section above
2. Open an issue on GitHub
3. Review AWS Bedrock documentation

---

**Made with ❤️ for job seekers everywhere**
