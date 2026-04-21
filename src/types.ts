export interface Message {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  sources?: string[];
  timestamp: Date;
}

export interface Chunk {
  text: string;
  embedding: number[];
  metadata: {
    source: string;
    page?: number;
  };
}

export interface RAGState {
  isUploading: boolean;
  isChatting: boolean;
  documents: string[];
  messages: Message[];
}
