# NoteBook LLM RAG

A powerful **Retrieval-Augmented Generation (RAG)** system built with Node.js that enables intelligent question-answering across multiple content types including PDFs, web URLs, YouTube videos, and raw text.

## 🚀 Features

### Multi-Content RAG Support
- **📄 PDF Documents** - Upload and index PDF files for intelligent search
- **🌐 Web URLs** - Extract and index content from web pages
- **🎥 YouTube Videos** - Process video transcripts for Q&A
- **📝 Raw Text** - Index custom text content directly

### Advanced AI Capabilities
- **Vector Embeddings** - Uses OpenAI's `text-embedding-3-large` model
- **Semantic Search** - Qdrant vector database for similarity search
- **Intelligent Chat** - GPT-4 powered responses with document context
- **Source Attribution** - Responses include citations and metadata

## 🛠️ Tech Stack

- **Backend**: Node.js, Express.js
- **AI/ML**: OpenAI GPT-4, LangChain
- **Vector Database**: Qdrant
- **Document Processing**: PDF-parse, Cheerio, YouTube transcript extraction
- **File Upload**: Multer

## 📋 Prerequisites

- Node.js (v16 or higher)
- Docker (for Qdrant vector database)
- OpenAI API key
- Qdrant API key (optional, for cloud deployment)

## 🔧 Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd NoteBook-LLM-RAG
   ```

2. **Install dependencies**
   ```bash
   npm install
   ```

3. **Set up environment variables**
   ```bash
   cp .env.example .env
   ```
   
   Edit `.env` file with your credentials:
   ```env
   OPENAI_API_KEY=your_openai_api_key_here
   QDRANT_URL=http://localhost:6333
   QDRANT_API_KEY=your_qdrant_api_key_here
   ```

4. **Start Qdrant vector database**
   ```bash
   docker-compose up -d
   ```

5. **Start the server**
   ```bash
   # Development mode
   npm run dev
   
   # Production mode
   npm start
   ```

The server will start on `http://localhost:5000`

## 📚 API Endpoints

### PDF Document Operations

#### Upload and Index PDF
```http
POST /api/rag/index
Content-Type: multipart/form-data

Body: pdfFile (file upload)
```

**Response:**
```json
{
  "message": "PDF indexed successfully",
  "chunks": 15,
  "filename": "document.pdf"
}
```

### Chat with Documents

#### RAG-Based Chat
```http
POST /api/rag/chat
Content-Type: application/json

{
  "query": "What is the main topic discussed in the document?"
}
```

**Response:**
```json
{
  "answer": "Based on the indexed documents, the main topic is..."
}
```

### Raw Text Operations

#### Index Text Content
```http
POST /api/rag/upload-text
Content-Type: application/json

{
  "text": "Your text content to be indexed..."
}
```

#### Search Notebook Documents
```http
POST /api/rag/notebook-docs
Content-Type: application/json

{
  "query": "search query",
  "limit": 5
}
```

### Web URL Operations

#### Index Web Content
```http
POST /api/rag/url-loader
Content-Type: application/json

{
  "url": "https://example.com"
}
// OR
{
  "urls": ["https://example1.com", "https://example2.com"]
}
```

#### Get Indexed URLs
```http
POST /api/rag/get-url-docs
```

### YouTube Operations

#### Index YouTube Transcript
```http
POST /api/rag/youtube/upload
Content-Type: application/json

{
  "url": "https://www.youtube.com/watch?v=VIDEO_ID"
}
```

#### Ask Questions About YouTube Videos
```http
POST /api/rag/youtube/ask
Content-Type: application/json

{
  "question": "What are the key points discussed in the video?"
}
```

**Response:**
```json
{
  "answer": "The key points discussed include...",
  "author": "Channel Name",
  "title": "Video Title"
}
```

## 🏗️ Architecture

### Project Structure
```
src/
├── config/
│   ├── openai.js          # OpenAI client configuration
│   └── qdrant.js          # Qdrant vector store setup
├── controllers/
│   └── ragController.js   # Main RAG operation handlers
├── routes/
│   └── ragRoutes.js       # API route definitions
└── services/
    ├── chatService.js     # RAG chat implementation
    └── indexingService.js # Document indexing logic
```

### Data Flow
1. **Content Input** → Various sources (PDF, URL, YouTube, Text)
2. **Processing** → Text extraction and chunking
3. **Embedding** → OpenAI embeddings generation
4. **Storage** → Qdrant vector database
5. **Retrieval** → Similarity search for relevant chunks
6. **Generation** → GPT-4 powered response with context

### Vector Collections
- `notebook-llm-rag` - Main collection for PDFs and web content
- `notebook_docs` - Raw text content
- `youtube_docs` - YouTube video transcripts

## 🔍 Usage Examples

### 1. PDF Document Q&A
```bash
# Upload PDF
curl -X POST http://localhost:5000/api/rag/index \
  -F "pdfFile=@document.pdf"

# Ask questions
curl -X POST http://localhost:5000/api/rag/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "Summarize the key findings"}'
```

### 2. YouTube Video Analysis
```bash
# Index video transcript
curl -X POST http://localhost:5000/api/rag/youtube/upload \
  -H "Content-Type: application/json" \
  -d '{"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"}'

# Ask about the video
curl -X POST http://localhost:5000/api/rag/youtube/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is this video about?"}'
```

### 3. Web Content Indexing
```bash
# Index web pages
curl -X POST http://localhost:5000/api/rag/url-loader \
  -H "Content-Type: application/json" \
  -d '{"urls": ["https://example.com", "https://docs.example.com"]}'
```

## ⚙️ Configuration

### Environment Variables
| Variable | Description | Default |
|----------|-------------|---------|
| `OPENAI_API_KEY` | OpenAI API key for embeddings and chat | Required |
| `QDRANT_URL` | Qdrant database URL | `http://localhost:6333` |
| `QDRANT_API_KEY` | Qdrant API key (for cloud) | Optional |
| `PORT` | Server port | `5000` |

### Chunking Strategy
- **PDF/Text**: 1000 characters with 200 overlap
- **Web Content**: 2000 characters with 200 overlap
- **YouTube**: 1000 characters with 200 overlap

## 🚨 Error Handling

The API returns structured error responses:

```json
{
  "error": "Detailed error message"
}
```

Common HTTP status codes:
- `400` - Bad Request (missing parameters)
- `404` - Not Found (no documents indexed)
- `500` - Internal Server Error

## 🔒 Security Considerations

- API keys stored in environment variables
- File uploads limited to PDF format
- Input validation on all endpoints
- No hardcoded credentials in source code

## 🧪 Testing

```bash
# Run tests (when implemented)
npm test

# Check server health
curl http://localhost:5000/api/rag/notebook-docs \
  -H "Content-Type: application/json" \
  -d '{"query": "test"}'
```

## 📈 Performance Tips

1. **Chunk Size Optimization** - Adjust chunk sizes based on content type
2. **Embedding Model** - Using `text-embedding-3-large` for better accuracy
3. **Retrieval Limit** - Limit retrieved chunks (k=3-5) for optimal performance
4. **Collection Strategy** - Separate collections for different content types

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the ISC License - see the [LICENSE](LICENSE) file for details.

## 🆘 Troubleshooting

### Common Issues

**Qdrant Connection Error**
```bash
# Ensure Qdrant is running
docker-compose up -d
docker ps | grep qdrant
```

**OpenAI API Errors**
- Verify API key is valid and has sufficient credits
- Check rate limits and quotas

**File Upload Issues**
- Ensure PDF files are valid and not corrupted
- Check file size limits (default: no limit set)

**Memory Issues**
- Monitor server memory usage with large documents
- Consider implementing document cleanup strategies

## 📞 Support

For support and questions:
- Create an issue in the repository
- Check existing documentation
- Review API endpoint examples

---

**Built with ❤️ using Node.js, OpenAI, and Qdrant**