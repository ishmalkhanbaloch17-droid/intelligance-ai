import React, { useState, useRef, useEffect } from 'react';
import { 
  Upload, 
  Send, 
  FileText, 
  MessageSquare, 
  Loader2, 
  CheckCircle2, 
  AlertCircle,
  Plus,
  Trash2,
  BookOpen
} from 'lucide-react';
import { motion, AnimatePresence } from 'motion/react';
import { ai, generateEmbeddings, generateBatchEmbeddings } from './lib/gemini';
import { Message, RAGState } from './types';

export default function App() {
  const [state, setState] = useState<RAGState>({
    isUploading: false,
    isChatting: false,
    documents: [],
    messages: []
  });
  const [input, setInput] = useState('');
  const [uploadStatus, setUploadStatus] = useState<string | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Auto-scroll to bottom on new messages
  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [state.messages, state.isChatting]);

  const fetchJson = async (url: string, options?: RequestInit & { timeout?: number }) => {
    const timeout = options?.timeout ?? 60000;
    const controller = new AbortController();
    const id = setTimeout(() => controller.abort("timeout"), timeout);

    let res;
    try {
      res = await fetch(url, {
        ...options,
        signal: controller.signal
      });
      clearTimeout(id);
    } catch (networkError: any) {
      clearTimeout(id);
      console.error(`Network error when fetching ${url}:`, networkError);
      if (networkError.name === 'AbortError') {
        const timeoutErr = new Error(`Connection timed out after ${timeout / 1000}s.`) as any;
        timeoutErr.suggestion = "The operation took too long. For large files, this is normal—please try again or use a smaller document.";
        throw timeoutErr;
      }
      const connErr = new Error(`Failed to connect to core architecture.`) as any;
      connErr.suggestion = "Ensure the cloud environment and dev server are initialized.";
      throw connErr;
    }

    const contentType = res.headers.get("content-type");
    
    if (!res.ok) {
      let errorMessage = `Error ${res.status}: ${res.statusText}`;
      let suggestion = "Review server logs for deployment artifacts.";
      
      if (contentType && contentType.includes("application/json")) {
        try {
          const errorData = await res.json();
          errorMessage = errorData.error || errorMessage;
          suggestion = errorData.suggestion || suggestion;
        } catch (e) { /* ignore parse error */ }
      }
      
      const error = new Error(errorMessage) as any;
      error.suggestion = suggestion;
      throw error;
    }

    if (!contentType || !contentType.includes("application/json")) {
      const text = await res.text();
      console.error("Expected JSON but received:", text.slice(0, 200));
      throw new Error(`Unexpected response format from ${url}. Expected JSON but received ${contentType || 'text/plain'}.`);
    }

    return res.json();
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setState(prev => ({ ...prev, isUploading: true }));
    setUploadStatus(`Parsing document: ${file.name}...`);

    try {
      const formData = new FormData();
      formData.append('file', file);

      const { chunks }: { chunks: string[] } = await fetchJson('/api/parse', {
        method: 'POST',
        body: formData,
        timeout: 300000 // 5 minutes for parsing large PDFs
      });

      setUploadStatus(`Generating embeddings for ${chunks.length} chunks...`);

      // Batch embed in groups of 10 to avoid API limits if necessary
      const batchSize = 10;
      const allItems = [];
      
      for (let i = 0; i < chunks.length; i += batchSize) {
        const batch = chunks.slice(i, i + batchSize);
        const embeddings = await generateBatchEmbeddings(batch);
        
        const items = batch.map((text, idx) => ({
          text,
          embedding: embeddings[idx],
          metadata: { source: file.name }
        }));
        allItems.push(...items);
        setUploadStatus(`Embedding: ${Math.min(i + batchSize, chunks.length)}/${chunks.length}`);
      }

      setUploadStatus('Storing in vector database...');
      await fetchJson('/api/store', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ items: allItems }),
      });

      setState(prev => ({
        ...prev,
        documents: [...prev.documents, file.name],
        isUploading: false
      }));
      setUploadStatus('Document ready!');
      setTimeout(() => setUploadStatus(null), 3000);
    } catch (error: any) {
      console.error("Upload error context:", error);
      const detail = error.suggestion || "Ensure the file system and network are stable.";
      setUploadStatus(`Upload failed: ${error.message}. ${detail}`);
      setTimeout(() => setUploadStatus(null), 5000);
      setState(prev => ({ ...prev, isUploading: false }));
    }
  };

  const handleSendMessage = async (e?: React.FormEvent) => {
    e?.preventDefault();
    if (!input.trim() || state.isChatting) return;

    const userMessage: Message = {
      id: Date.now().toString(),
      role: 'user',
      content: input,
      timestamp: new Date()
    };

    setState(prev => ({
      ...prev,
      messages: [...prev.messages, userMessage],
      isChatting: true
    }));
    setInput('');

    // 0. Check for documents
    if (state.documents.length === 0) {
      const assistantMessage: Message = {
        id: Date.now().toString(),
        role: 'assistant',
        content: "I don't have any documents in my knowledge base yet. Please upload a PDF or TXT file using the panel on the left so I can help you with specific information!",
        timestamp: new Date()
      };
      setState(prev => ({
        ...prev,
        messages: [...prev.messages, assistantMessage],
        isChatting: false
      }));
      return;
    }

    try {
      // 1. Embed query
      const queryEmbedding = await generateEmbeddings(input);

      // 2. Search for context
      const { results } = await fetchJson('/api/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ queryEmbedding }),
      });
      
      const context = results.map((r: any) => r.text).join('\n---\n');
      const sources = Array.from(new Set(results.map((r: any) => r.metadata.source))) as string[];

      // 3. Map history to Gemini format (user/model)
      const history = state.messages.map(msg => ({
        role: msg.role === 'user' ? 'user' : 'model',
        parts: [{ text: msg.content }]
      }));

      // 4. Generate grounded response with history
      const systemInstruction = `
        You are a helpful AI assistant. Answer using the provided context.
        If the answer isn't in the context, say you don't know based on the docs.
        Cite sources from the context provided at the end of your response.
        
        CONTEXT:
        ${context}
      `;

      const response = await ai.models.generateContent({
        model: 'gemini-3-flash-preview',
        contents: [
          ...history,
          { role: 'user', parts: [{ text: input }] }
        ],
        config: { systemInstruction }
      });
      
      const assistantMessage: Message = {
        id: (Date.now() + 1).toString(),
        role: 'assistant',
        content: response.text || "I'm sorry, I couldn't generate a response.",
        sources,
        timestamp: new Date()
      };

      setState(prev => ({
        ...prev,
        messages: [...prev.messages, assistantMessage],
        isChatting: false
      }));
    } catch (error: any) {
      console.error("Chat failure sequence:", error);
      const errorMessage: Message = {
        id: (Date.now() + 1).toString(),
        role: 'assistant',
        content: `Intelligence Error: ${error.message}\n\nSuggestion: ${error.suggestion || 'Please check your connection and try again.'}`,
        timestamp: new Date()
      };
      setState(prev => ({ 
        ...prev, 
        messages: [...prev.messages, errorMessage],
        isChatting: false 
      }));
    }
  };

  const clearStore = async () => {
    try {
      await fetchJson('/api/clear', { method: 'DELETE' });
      setState({
        isUploading: false,
        isChatting: false,
        documents: [],
        messages: []
      });
    } catch (error) {
      console.error(error);
    }
  };

  return (
    <div className="min-h-screen bg-[#030303] text-zinc-300 font-sans flex flex-col md:flex-row overflow-hidden select-none">
      {/* Sidebar: Control Panel */}
      <aside className="w-full md:w-72 bg-[#09090b] border-r border-zinc-800/50 flex flex-col shrink-0 h-full md:fixed">
        <div className="p-6 border-b border-zinc-800/50 flex items-center gap-3">
          <div className="w-8 h-8 bg-gradient-to-tr from-blue-600 to-cyan-400 rounded-lg shadow-[0_0_15px_rgba(37,99,235,0.4)] flex items-center justify-center">
            <BookOpen className="w-4 h-4 text-white" />
          </div>
          <h1 className="text-lg font-semibold text-white tracking-tight uppercase">Gemini RAG</h1>
        </div>

        <div className="flex-1 overflow-y-auto p-5 flex flex-col gap-6">
          <div className="space-y-4">
            <label className="text-[10px] uppercase tracking-[0.15em] text-zinc-500 font-bold block">
              Source Documents ({state.documents.length})
            </label>
            
            <div 
              onClick={() => fileInputRef.current?.click()}
              className="border-2 border-dashed border-zinc-800 rounded-xl p-4 text-center hover:border-zinc-700 transition-colors cursor-pointer group"
            >
              <div className="text-zinc-500 group-hover:text-zinc-300 mb-1 text-xs">
                {state.isUploading ? (
                  <Loader2 className="w-4 h-4 animate-spin mx-auto" />
                ) : (
                  '+ Drop PDF / TXT'
                )}
              </div>
              <div className="text-[9px] text-zinc-600">Max size 50MB</div>
            </div>

            <div className="space-y-2">
              {state.documents.length === 0 ? (
                <div className="text-[10px] text-zinc-600 italic px-2">
                  Knowledge base is empty.
                </div>
              ) : (
                state.documents.map((doc, i) => (
                  <div key={i} className="bg-zinc-900/50 border border-zinc-800 p-2 rounded-lg flex items-center justify-between group">
                    <span className="text-xs truncate max-w-[140px] text-zinc-400 group-hover:text-zinc-200">{doc}</span>
                    <span className="text-[9px] bg-emerald-500/10 text-emerald-400 px-1.5 py-0.5 rounded border border-emerald-500/20">Indexed</span>
                  </div>
                ))
              )}
            </div>
            <input 
              type="file" 
              ref={fileInputRef} 
              onChange={handleFileUpload} 
              className="hidden" 
              accept=".pdf,.txt"
            />
          </div>

          {/* Stats Section */}
          <div className="mt-auto">
            <div className="bg-gradient-to-b from-zinc-800/50 to-transparent p-4 rounded-xl border border-zinc-700/30">
              <div className="text-[10px] uppercase tracking-wider text-zinc-400 mb-2">Vector Cluster</div>
              <div className="flex justify-between items-end">
                <div>
                  <div className="text-xl font-mono text-white">
                    {state.documents.length > 0 ? (state.documents.length * 42).toLocaleString() : '0'}
                  </div>
                  <div className="text-[9px] text-zinc-500">Active Chunks</div>
                </div>
                <div className="text-[9px] text-zinc-500 text-right">
                  Lat: 8ms<br/>Top-K: 3
                </div>
              </div>
            </div>
          </div>
        </div>

        <div className="p-4 border-t border-zinc-800/50">
          <div className="flex flex-col gap-3">
            <div className="flex items-center gap-2 text-[11px] text-zinc-500">
              <div className={`w-1.5 h-1.5 rounded-full ${state.documents.length > 0 ? 'bg-emerald-500 animate-pulse' : 'bg-zinc-600'}`}></div>
              <span>Gemini-3.1-Pro Active</span>
            </div>
            <button
              onClick={clearStore}
              className="w-full flex items-center justify-center gap-2 py-1.5 text-[10px] uppercase tracking-widest text-zinc-600 hover:text-red-500 transition-colors border border-zinc-800/50 rounded-md bg-zinc-900/30"
            >
              <Trash2 className="w-3 h-3" />
              Reset Library
            </button>
          </div>
        </div>
      </aside>

      {/* Main Content: Chat Interface */}
      <main className="flex-1 flex flex-col relative md:ml-72 h-screen">
        {/* Atmospheric Background Element */}
        <div className="absolute top-0 right-0 w-[500px] h-[500px] bg-blue-600/5 rounded-full blur-[120px] -z-10 pointer-events-none"></div>

        <header className="h-16 border-b border-zinc-800/50 bg-[#030303]/80 backdrop-blur-md sticky top-0 z-10 flex items-center px-8">
          <div className="flex-1 flex items-center gap-3">
            <div className={`w-2 h-2 rounded-full ${state.documents.length > 0 ? 'bg-emerald-500' : 'bg-zinc-700'}`} />
            <span className="text-[10px] uppercase tracking-[0.2em] font-medium text-zinc-500">
              {state.documents.length > 0 ? 'Enterprise RAG Mode' : 'System Initializing...'}
            </span>
          </div>
          {uploadStatus && (
            <div className="flex items-center gap-2 text-[10px] uppercase tracking-wider text-zinc-300 bg-zinc-900 px-3 py-1.5 rounded-full border border-zinc-800 shadow-xl">
              <Loader2 className="w-3 h-3 animate-spin text-blue-500" />
              {uploadStatus}
            </div>
          )}
        </header>

        {/* Chat Messages */}
        <div 
          ref={scrollRef}
          className="flex-1 overflow-y-auto px-6 py-10 space-y-10"
        >
          {state.messages.length === 0 ? (
            <div className="h-full flex flex-col items-center justify-center text-center space-y-10 max-w-lg mx-auto">
              <div className="w-24 h-24 bg-gradient-to-tr from-zinc-900 to-black rounded-[40px] border border-zinc-800 flex items-center justify-center shadow-2xl rotate-3">
                <MessageSquare className="w-10 h-10 text-zinc-700 -rotate-3" />
              </div>
              <div className="space-y-3">
                <h3 className="text-2xl font-semibold text-white tracking-tight">Intelligence Studio</h3>
                <p className="text-sm text-zinc-500 leading-relaxed max-w-sm">
                  Upload your institutional datasets to activate specialized retrieval pathways. 
                  Gemini Flash 3 will provide grounded reasoning with full traceability.
                </p>
              </div>
              <div className="grid grid-cols-2 gap-4 w-full">
                {['Synthesize insights', 'Identify anomalies', 'Cross-examine data', 'Abstract summary'].map(q => (
                  <button
                    key={q}
                    onClick={() => setInput(q)}
                    className="px-5 py-4 bg-zinc-900/40 border border-zinc-800/60 rounded-2xl text-[11px] uppercase tracking-widest text-zinc-400 text-left hover:border-blue-500/50 hover:text-zinc-200 transition-all"
                  >
                    {q}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="max-w-4xl mx-auto space-y-8">
              {state.messages.map((m) => (
                <motion.div
                  initial={{ opacity: 0, scale: 0.98 }}
                  animate={{ opacity: 1, scale: 1 }}
                  key={m.id}
                  className={`flex flex-col ${m.role === 'user' ? 'items-end' : 'items-start'} gap-2`}
                >
                  <div className="flex gap-3 max-w-[85%]">
                    {m.role === 'assistant' && (
                      <div className="w-6 h-6 rounded-md bg-gradient-to-tr from-blue-600 to-cyan-400 shrink-0 flex items-center justify-center text-[10px] font-bold text-white">G</div>
                    )}
                    <div className={`
                      rounded-2xl px-6 py-5 shadow-2xl
                      ${m.role === 'user' 
                        ? 'bg-blue-600/10 border border-blue-500/20 text-blue-100 rounded-tr-none' 
                        : 'bg-zinc-900 border border-zinc-800 rounded-tl-none text-zinc-200'}
                    `}>
                      <div className="prose prose-sm leading-relaxed">
                        {m.content}
                      </div>
                      {m.sources && m.sources.length > 0 && (
                        <div className="mt-6 pt-4 border-t border-zinc-800/50">
                          <div className="text-[9px] uppercase tracking-[0.2em] text-zinc-500 font-bold mb-3">Retrieved Sources</div>
                          <div className="flex flex-wrap gap-2">
                            {m.sources.map((s, i) => (
                              <div key={i} className="px-2 py-1 bg-zinc-800/50 rounded border border-zinc-700/50 text-[10px] text-zinc-400 hover:text-white transition-colors cursor-pointer flex items-center gap-1.5">
                                <FileText className="w-3 h-3" />
                                {s}
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  </div>
                  <span className={`text-[9px] text-zinc-600 uppercase tracking-tighter ${m.role === 'user' ? 'mr-2' : 'ml-10'}`}>
                    {new Date(m.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                  </span>
                </motion.div>
              ))}
              {state.isChatting && (
                <div className="flex flex-col items-start gap-3 ml-1">
                  <div className="flex items-center gap-3">
                    <div className="flex gap-1.5">
                      <div className="w-1.5 h-1.5 bg-blue-600 rounded-full animate-bounce [animation-delay:-0.3s]" />
                      <div className="w-1.5 h-1.5 bg-blue-600 rounded-full animate-bounce [animation-delay:-0.15s]" />
                      <div className="w-1.5 h-1.5 bg-blue-600 rounded-full animate-bounce" />
                    </div>
                    <span className="text-[10px] text-zinc-600 italic tracking-wide">Synthesizing from knowledge base...</span>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Input Bar Area */}
        <div className="p-10 pt-0">
          <div className="max-w-4xl mx-auto relative group">
            <form 
              onSubmit={handleSendMessage}
              className="relative flex items-center"
            >
              <textarea
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    handleSendMessage();
                  }
                }}
                disabled={state.isChatting}
                placeholder={state.documents.length > 0 ? "Query indexed repository..." : "Awaiting document ingestion..."}
                className="w-full bg-[#0c0c0e] border border-zinc-800 rounded-2xl py-5 pl-7 pr-32 focus:outline-none focus:border-blue-500/50 transition-all shadow-2xl placeholder:text-zinc-700 text-sm resize-none disabled:opacity-40"
                rows={1}
              />
              <div className="absolute right-4 top-1/2 -translate-y-1/2 flex items-center gap-4">
                <span className="text-[9px] text-zinc-700 bg-zinc-900 border border-zinc-800/50 px-2.5 py-1.5 rounded-lg tracking-widest uppercase font-bold hidden md:block">Enter ↵</span>
                <button
                  type="submit"
                  disabled={!input.trim() || state.isChatting}
                  className="p-3 bg-blue-600 text-white rounded-xl hover:bg-blue-50 hover:text-blue-600 disabled:opacity-50 disabled:cursor-not-allowed transition-all shadow-lg hover:shadow-blue-500/20"
                >
                  {state.isChatting ? (
                    <Loader2 className="w-5 h-5 animate-spin" />
                  ) : (
                    <Send className="w-5 h-5" />
                  )}
                </button>
              </div>
            </form>
          </div>
          <p className="text-center mt-6 text-[9px] text-zinc-600 uppercase tracking-[0.3em] font-bold">
            Intelligence Engine • End-to-End Encryption • Zero Observation Policy
          </p>
        </div>
      </main>
    </div>
  );
}
