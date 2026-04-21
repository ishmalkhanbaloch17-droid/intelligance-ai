import express from "express";
import { createServer as createViteServer } from "vite";
import path from "path";
import { fileURLToPath } from "url";
import multer from "multer";
import { createRequire } from "module";
const require = createRequire(import.meta.url);

// Robust PDF engine loading
let pdfLib: any = null;
try {
  const pdfModule = require("pdf-parse");
  if (typeof pdfModule === 'function') {
    pdfLib = pdfModule;
  } else if (pdfModule && typeof pdfModule.default === 'function') {
    pdfLib = pdfModule.default;
  } else if (typeof pdfModule === 'object') {
    // Look for any function in the module exports
    for (const key in pdfModule) {
      if (typeof pdfModule[key] === 'function') {
        pdfLib = pdfModule[key];
        break;
      }
    }
  }
} catch (e) {
  console.error("Failed to load pdf-parse:", e);
}

import fs from "fs";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

async function startServer() {
  const app = express();
  const PORT = 3000;

  app.use(express.json({ limit: '200mb' }));
  app.use(express.urlencoded({ limit: '200mb', extended: true }));

  // Basic health check
  app.get("/api/health", (req, res) => {
    res.json({ status: "ok", timestamp: new Date().toISOString() });
  });

  // Basic in-memory vector store for demo purposes
  // In a real production app, this would be Pinecone or Supabase
  let vectorStore: { text: string; embedding: number[]; metadata: any }[] = [];

  const upload = multer({ 
    storage: multer.memoryStorage(),
    limits: { fileSize: 100 * 1024 * 1024 } // 100MB limit for uploads
  });

  // Request logger for API
  app.use('/api', (req, res, next) => {
    console.log(`[API ${new Date().toISOString()}] ${req.method} ${req.url}`);
    next();
  });

  // Parsing documents
  app.post("/api/parse", upload.single('file'), async (req, res) => {
    try {
      if (!req.file) {
        console.error("No file in request");
        return res.status(400).json({ 
          error: "No file uploaded", 
          code: "MISSING_FILE",
          suggestion: "Please select a PDF or TXT file to upload." 
        });
      }

      console.log(`Parsing file: ${req.file.originalname}, Type: ${req.file.mimetype}, Size: ${req.file.size}`);

      const fileType = req.file.mimetype;
      const fileName = req.file.originalname.toLowerCase();
      let text = "";

      if (fileType === "application/pdf" || fileName.endsWith('.pdf')) {
        try {
          if (typeof pdfLib !== 'function') {
            throw new Error("PDF parsing engine is not properly initialized. Contact administrator.");
          }
          const data = await pdfLib(req.file.buffer);
          text = data.text;
        } catch (pdfError) {
          console.error("PDF Parse specific error:", pdfError);
          throw new Error(pdfError instanceof Error ? pdfError.message : "Could not extract text from PDF");
        }
      } else if (fileType === "text/plain" || fileName.endsWith('.txt')) {
        text = req.file.buffer.toString('utf-8');
      } else {
        console.warn(`Unsupported file type attempted: ${fileType} for ${fileName}`);
        return res.status(400).json({ 
          error: "Unsupported file type", 
          code: "INVALID_FILE_TYPE",
          suggestion: "The intelligence engine currently only supports .pdf and .txt formats." 
        });
      }

      if (!text || text.trim().length === 0) {
        console.warn("Extracted text is empty");
        return res.status(400).json({ 
          error: "Empty document", 
          code: "EMPTY_TEXT",
          suggestion: "The document appears to be empty or contains only images. Try an OCR-processed document." 
        });
      }

      // Basic chunking logic
      const chunks = chunkText(text, 1000, 200);
      console.log(`Successfully parsed into ${chunks.length} chunks`);

      res.json({ chunks });
    } catch (error) {
      console.error("Parsing breakdown:", error);
      res.status(500).json({ 
        error: "Failed to parse document",
        details: error instanceof Error ? error.message : "Unknown error"
      });
    }
  });

  // Simple cosine similarity search
  app.post("/api/store", (req, res) => {
    const { items } = req.body;
    if (!items || !Array.isArray(items)) {
      return res.status(400).json({ error: "Invalid data format. Expected 'items' array." });
    }
    vectorStore.push(...items);
    res.json({ status: "ok", count: vectorStore.length });
  });

  app.post("/api/query", (req, res) => {
    const { queryEmbedding, topK = 3 } = req.body;
    
    if (!queryEmbedding) return res.status(400).json({ error: "No query embedding" });

    // Perform similarity search
    const results = vectorStore
      .map(item => ({
        ...item,
        score: cosineSimilarity(queryEmbedding, item.embedding)
      }))
      .sort((a, b) => b.score - a.score)
      .slice(0, topK);

    res.json({ results: results.map(r => ({ text: r.text, metadata: r.metadata, score: r.score })) });
  });

  app.delete("/api/clear", (req, res) => {
    vectorStore = [];
    res.json({ status: "ok" });
  });

  // API 404 handler - Before Vite middleware
  app.use('/api', (req, res) => {
    res.status(404).json({ error: `API route not found: ${req.method} ${req.originalUrl}` });
  });

  // Global Error Handler
  app.use((err: any, req: express.Request, res: express.Response, next: express.NextFunction) => {
    console.error("Unhandled Error:", err);
    if (req.path.startsWith('/api')) {
      return res.status(500).json({ error: "Internal Server Error", details: err.message });
    }
    next(err);
  });

  // Vite middleware for development
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://localhost:${PORT}`);
  });
}

function chunkText(text: string, size: number, overlap: number): string[] {
  if (size <= 0) size = 1000;
  if (overlap >= size) overlap = Math.floor(size / 4);
  
  const chunks: string[] = [];
  let start = 0;
  
  // Clean text
  const cleanText = text.replace(/\s+/g, ' ').trim();
  
  if (!cleanText) return [];

  while (start < cleanText.length) {
    let end = start + size;
    if (end < cleanText.length) {
      // Find a space to split at
      const lastSpace = cleanText.lastIndexOf(' ', end);
      if (lastSpace > start) {
        end = lastSpace;
      }
    }
    chunks.push(cleanText.slice(start, end).trim());
    start = end - overlap;
    if (start < 0) start = 0;
    
    // Safety break to prevent infinite loops if overlap logic fails
    if (start >= end) {
      start = end + 1;
    }
  }
  return chunks;
}

function cosineSimilarity(vecA: number[], vecB: number[]): number {
  if (!vecA || !vecB || vecA.length !== vecB.length) return 0;
  let dotProduct = 0;
  let mA = 0;
  let mB = 0;
  for (let i = 0; i < vecA.length; i++) {
    dotProduct += vecA[i] * vecB[i];
    mA += vecA[i] * vecA[i];
    mB += vecB[i] * vecB[i];
  }
  mA = Math.sqrt(mA);
  mB = Math.sqrt(mB);
  if (mA === 0 || mB === 0) return 0;
  return dotProduct / (mA * mB);
}

startServer();
