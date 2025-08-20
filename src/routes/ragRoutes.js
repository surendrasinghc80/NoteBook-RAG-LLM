/**
 * RAG API Routes
 *
 * Defines all REST API endpoints for the Notebook LLM RAG application.
 * This router handles multiple content types and RAG operations:
 *
 * Endpoints:
 * - POST /api/rag/index - Upload and index PDF files
 * - POST /api/rag/chat - Chat with indexed documents using RAG
 * - POST /api/rag/upload-text - Index raw text content
 * - POST /api/rag/notebook-docs - Search notebook documents
 * - POST /api/rag/url-loader - Index web URL content
 * - POST /api/rag/get-url-docs - Retrieve indexed URL documents
 * - POST /api/rag/youtube/upload - Index YouTube video transcripts
 * - POST /api/rag/youtube/ask - Ask questions about YouTube videos
 */

import express from "express";
import multer from "multer";
import {
  indexPDFUploadController,
  chatController,
  addRawTextController,
  getNotebookDocsController,
  urlLoaderController,
  getUrlLoaderController,
  uploadYoutubeTranscript,
  askYoutubeQuestion,
} from "../controllers/ragController.js";

// Initialize Express router
const router = express.Router();

// Configure multer for file uploads with increased size limits (PDFs stored in uploads/ directory)
const upload = multer({
  dest: "uploads/",
  limits: {
    fileSize: 100 * 1024 * 1024, // 100MB file size limit
    fieldSize: 100 * 1024 * 1024, // 100MB field size limit
  },
});

// ========== PDF Document Routes ==========
// Upload and index PDF files for RAG functionality
router.post("/index", upload.single("pdfFile"), indexPDFUploadController);

// ========== Chat Routes ==========
// Chat with indexed documents using RAG
router.post("/chat", chatController);

// ========== Text Content Routes ==========
// Index raw text content directly
router.post("/upload-text", addRawTextController);

// Search and retrieve notebook documents
router.post("/notebook-docs", getNotebookDocsController);

// ========== Web URL Routes ==========
// Index content from web URLs
router.post("/url-loader", urlLoaderController);

// Retrieve indexed URL documents
router.post("/get-url-docs", getUrlLoaderController);

// ========== YouTube Video Routes ==========
// Index YouTube video transcripts
router.post("/youtube/upload", uploadYoutubeTranscript);

// Ask questions about indexed YouTube videos
router.post("/youtube/ask", askYoutubeQuestion);

// Export configured router
export default router;
