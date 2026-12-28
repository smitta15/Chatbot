# 🤖 LangGraph AI Chatbot

An AI-powered conversational chatbot built with **LangGraph** that can understand and answer questions from PDF documents while also supporting real-time conversations.

The application allows users to upload PDF documents, ask questions about their content, continue normal conversations with the chatbot, and preserve conversation history using a database.

## 🚀 Features

* 📄 **PDF Processing** — Upload and parse PDF documents.
* 🔍 **Document Question Answering** — Ask questions based on the content of uploaded PDFs.
* 🤖 **AI-Powered Responses** — Uses an LLM to understand questions and generate answers.
* 💬 **Real-Time Conversations** — Supports interactive conversations with the chatbot.
* 🧠 **Conversational Context** — Maintains relevant conversation context during interactions.
* 💾 **Conversation Storage** — Stores conversations and chat history in a database.
* 🔄 **LangGraph Workflow** — Uses LangGraph to manage the chatbot's AI workflow.
* 📚 **Document-Based Assistance** — Helps users understand and solve questions from uploaded documents.

## 🧠 How It Works

The application combines document processing, AI reasoning, and conversational memory.

```text
                    User
                      │
                      ▼
              Upload PDF / Ask Question
                      │
                      ▼
                PDF Processing
                      │
                      ▼
             Text Extraction
                      │
                      ▼
          Document Processing / Retrieval
                      │
                      ▼
                  LangGraph
                      │
             ┌────────┴────────┐
             │                 │
             ▼                 ▼
       Document Context    Conversation
             │                 │
             └────────┬────────┘
                      ▼
                    LLM
                      │
                      ▼
               Generated Answer
                      │
                      ▼
              Store Conversation
                      │
                      ▼
                    User
```

## 📄 PDF Question Answering

Users can provide a PDF document and ask questions related to its content.

For example:

```text
User uploads:
Machine Learning Notes.pdf
```

The user can then ask:

```text
What is supervised learning?
```

The chatbot processes the document and generates an answer based on the available PDF content.

Users can also ask follow-up questions to continue the conversation.

## 💬 Conversational Chat

The application is not limited to one-off PDF questions.

Users can have ongoing conversations with the chatbot, allowing them to ask follow-up questions and continue discussing a topic.

Example:

```text
User:
What is supervised learning?

AI:
Supervised learning is a machine learning approach...

User:
What are its main types?

AI:
The two main types are classification and regression...

User:
Can you give me an example of each?

AI:
Sure...
```

## 🧩 LangGraph Architecture

LangGraph is used to structure the chatbot workflow as a graph of processing steps.

A simplified workflow can be represented as:

```text
START
  │
  ▼
Receive User Query
  │
  ▼
Determine Query Type
  │
  ├───────────────┐
  │               │
  ▼               ▼
PDF / Document   General
Question         Conversation
  │               │
  ▼               ▼
Retrieve         Process
Relevant         Conversation
Context          Context
  │               │
  └───────┬───────┘
          ▼
        LLM
          │
          ▼
      AI Response
          │
          ▼
   Save Conversation
          │
          ▼
         END
```

This architecture makes the chatbot workflow easier to extend and maintain.

## 💾 Conversation Database

The application stores conversation information in a database.

This allows the system to maintain chat history instead of treating every interaction as completely independent.

The database can be used to store information such as:

* User conversations
* Messages
* Questions
* AI responses
* Conversation sessions
* Relevant metadata

> Update this section with the exact database technology used in your implementation.

## 🛠️ Technology Stack

### AI / Generative AI

* Large Language Models (LLMs)
* Natural Language Processing
* Retrieval-Augmented Generation concepts
* AI-powered question answering

### Agent / Workflow

* **LangGraph**
* LangChain ecosystem

### Document Processing

* PDF parsing
* Text extraction
* Document chunking / retrieval where applicable

### Backend

* Python

### Database

* sqlite3

### Frontend

* streamlit

## 📂 Project Structure

```text
LangGraph-AI-Chatbot/
│
├── app/
│   ├── ...
│
├── agents/
│   ├── ...
│
├── services/
│   ├── ...
│
├── database/
│   ├── ...
│
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── ...
```

> Update the structure above to match the actual project structure.

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/LangGraph-AI-Chatbot.git
cd LangGraph-AI-Chatbot
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file containing the credentials required by the application.

Example:

```env
LLM_API_KEY=your_api_key_here
DATABASE_URL=your_database_url_here
```

Use the actual variable names required by the project.

**Never commit `.env` or real API keys to GitHub.**

### 5. Run the application

Use the command required by your implementation.

For example:

```bash
python app.py
```

or:

```bash
streamlit run app.py
```

or:

```bash
uvicorn app.main:app --reload
```

## 🎯 Use Cases

This chatbot can be useful for:

* 📚 Studying from PDF notes
* 📖 Understanding textbooks and documentation
* 📝 Solving questions from educational documents
* 💻 Understanding technical documentation
* 🔎 Asking questions about research papers
* 💬 Having contextual AI conversations
* 🧑‍🎓 Interactive learning and study assistance

## 🔮 Future Improvements

* Multi-PDF conversations
* Source citations for generated answers
* Page-number references for PDF answers
* Improved document retrieval
* Conversation summarization
* User authentication
* Multiple conversation sessions
* Streaming responses
* Voice-based conversations
* Multilingual support
* Advanced agent routing
* Persistent long-term memory
* Document comparison
* Support for additional document formats

## 🔒 Security

Sensitive information should be stored using environment variables.

Do not commit:

```text
.env
API keys
passwords
access tokens
private credentials
```

Use `.env.example` to document required environment variables without exposing their values.

## 📌 Project Status

🚧 **Active Development**

The core chatbot functionality includes PDF parsing, document-based question answering, conversational interaction, LangGraph-based workflow management, and conversation persistence.

Additional features and production improvements can be added as the project evolves.

## 👩‍💻 Author

**Sujana Mitta**

Computer Science & Engineering
Rajiv Gandhi University of Knowledge Technologies

### Interests

* Artificial Intelligence
* Generative AI
* AI Agents
* LangGraph
* Large Language Models
* Natural Language Processing
* Retrieval-Augmented Generation
* Full-Stack Development

## ⭐ Project Goal

The goal of this project is to build an intelligent conversational assistant that can combine document understanding with interactive AI conversations.

By integrating **PDF processing, LangGraph workflows, LLMs, and persistent conversation storage**, the application provides users with an interactive way to understand documents and communicate with an AI assistant.
