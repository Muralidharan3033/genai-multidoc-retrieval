## Design and Implementation of a Multidocument Retrieval Agent Using LlamaIndex

### AIM:
To design and implement a multidocument retrieval agent using LlamaIndex to extract and synthesize information from multiple research articles, and to evaluate its performance by testing it with diverse queries, analyzing its ability to deliver concise, relevant, and accurate responses.


### Problem Statement

To design and implement a multi-document retrieval agent using LlamaIndex that can extract, retrieve, and synthesize information from multiple research papers. The system uses local language models and embedding techniques to provide concise, relevant, and accurate answers to user queries. Its performance is evaluated by testing different questions and analyzing its retrieval accuracy, relevance, and ability to compare information across documents.

### DESIGN STEPS:

#### STEP 1: Install and Import Required Libraries
- Install the required LlamaIndex libraries and dependencies.
- Import the necessary Python modules.
- Configure the Hugging Face embedding model.
- Initialize the local Ollama language model (Qwen 2.5 3B).

#### STEP 2: Load and Process Multiple Documents
- Load three research papers: Align-RUDDER, Axiomatic Value of Regularization, and Power Law.
- Extract text from PDF documents using PyMuPDF.
- Split documents into smaller text chunks using SentenceSplitter.
- Create a Vector Store Index for all documents.
- Create individual indexes for each research paper.
- Generate retrieval functions to search each paper.

#### STEP 3: Create and Test the Multi-Document Retrieval Agent
- Create a multi-document retrieval agent using LlamaIndex.
- Connect the research paper retrieval tools.
- Define a system prompt to guide the agent.
- Define an asynchronous function named `ask_question()` to interact with the agent.
- Test individual research paper queries.
- Compare information across multiple research papers.
#### STEP 4: Evaluate Agent Performance
- Test the system using different questions.
- Evaluate answer accuracy, relevance, and conciseness.
- Analyze the agent's ability to retrieve and synthesize information.
- Identify limitations and areas for improvement.

#### STEP 5: Generate Final Results
- Generate a combined summary of all three research papers.
- Display the evaluation results.
- Present the final project output and conclusion.

### PROGRAM:
```
# =====================================================
# 1. IMPORT LIBRARIES
# =====================================================

import os
import pymupdf
import nest_asyncio

from llama_index.core import (
    Document,
    Settings,
    VectorStoreIndex
)

from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama

nest_asyncio.apply()

print("Libraries imported successfully!")

# =====================================================
# 2. CONFIGURE LOCAL MODELS
# =====================================================

embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

llm = Ollama(
    model="qwen2.5:3b",
    request_timeout=180.0,
    context_window=8192
)

Settings.embed_model = embed_model
Settings.llm = llm

print("Models configured successfully!")


# =====================================================
# 3. LOAD RESEARCH PAPERS
# =====================================================

folder_path = r"C:\Users\acer\Research_Papers"

papers = [
    "28312_Reward_Redistribution_fo.pdf",
    "28435_The_Axiomatic_Value_of_R.pdf",
    "28445_The_Power_of_Power_Law_A.pdf"
]

paper_names = [
    "Power Law"
]

all_documents = []

for paper, name in zip(papers, paper_names):

    file_path = os.path.join(folder_path, paper)

    pdf = pymupdf.open(file_path)

    for page_number, page in enumerate(pdf):

        text = page.get_text()

        if text.strip():

            all_documents.append(
                Document(
                    text=text,
                    metadata={
                        "paper_name": name,
                        "page_label": str(page_number + 1)
                    }
                )
            )

    pdf.close()

print("Research papers loaded successfully!")
print("Total pages:", len(all_documents))

# =====================================================
# 4. SPLIT DOCUMENTS INTO CHUNKS
# =====================================================

splitter = SentenceSplitter(
    chunk_size=512,
    chunk_overlap=50
)

nodes = splitter.get_nodes_from_documents(all_documents)

print("Document processing completed!")
print("Total chunks:", len(nodes))


# =====================================================
# 5. CREATE VECTOR INDEX
# =====================================================

vector_index = VectorStoreIndex(nodes)

query_engine = vector_index.as_query_engine(
    similarity_top_k=5
)

print("Vector index created successfully!")

# =====================================================
# 6. CREATE INDIVIDUAL PAPER INDEXES
# =====================================================

paper_indexes = {}

for name in paper_names:

    paper_nodes = [
        node for node in nodes
        if node.metadata.get("paper_name") == name
    ]

    paper_indexes[name] = VectorStoreIndex(paper_nodes)

print("Individual paper indexes created!")


# =====================================================
# 7. CREATE RETRIEVAL FUNCTION
# =====================================================

def retrieve_information(paper_name, question):

    index = paper_indexes[paper_name]

    engine = index.as_query_engine(
        similarity_top_k=5
    )

    response = engine.query(question)

    return str(response)


# =====================================================
# 8. CREATE MULTI-DOCUMENT RETRIEVAL AGENT
# =====================================================

def research_agent(question):

    retrieved_information = {}

    for paper_name in paper_names:

        answer = retrieve_information(
            paper_name,
            question
        )

        retrieved_information[paper_name] = answer

    context = "\n\n".join(
        [
            f"Research Paper: {name}\nInformation: {answer}"
            for name, answer in retrieved_information.items()
        ]
    )

    prompt = f"""
    You are an intelligent research assistant.

    Answer the user's question using the retrieved
    information from the research papers.

    Rules:
    1. Use simple English.
    2. Give concise answers.
    3. Compare papers when required.
    4. Do not invent information.
    5. Mention when information is unavailable.

    Retrieved Information:

    {context}

    User Question:
    {question}

    Answer:
    """

    response = llm.complete(prompt)

    return str(response)


print("Multi-document retrieval agent created!")

# =====================================================
# 9. TEST INDIVIDUAL RESEARCH PAPERS
# =====================================================

questions = [
    (
        "Align-RUDDER",
        "Explain the main objective and contributions."
    ),
    (
        "Axiomatic Value of Regularization",
        "Explain the main objective and contributions."
    ),
    (
        "Power Law",
        "Explain the main objective and contributions."
    )
]

for paper_name, question in questions:

    print("\n" + "=" * 60)
    print("PAPER:", paper_name)
    print("=" * 60)

    answer = retrieve_information(
        paper_name,
        question
    )

    print(answer)

# =====================================================
# 10. TEST MULTI-DOCUMENT RETRIEVAL
# =====================================================

question = """
Compare all three research papers based on their
objectives, methods and important contributions.
"""

print("\n" + "=" * 60)
print("MULTI-DOCUMENT RETRIEVAL")
print("=" * 60)

answer = research_agent(question)

print(answer)

# =====================================================
# 11. EVALUATE WITH DIFFERENT QUERIES
# =====================================================

test_questions = [
    "What is the main objective of Align-RUDDER?",

    "What is the importance of regularization?",

    "Explain the main contribution of the Power Law paper.",

    "Compare the methods used in all three papers.",

    "Summarize the important findings of all three papers."
]

evaluation_results = []

for question in test_questions:

    print("\n" + "=" * 60)
    print("TEST QUESTION:", question)
    print("=" * 60)

    answer = research_agent(question)

    evaluation_results.append({
        "Question": question,
        "Answer": answer
    })

    print("ANSWER:")
    print(answer)

# =====================================================
# 12. FINAL PROJECT STATUS
# =====================================================

print("\n" + "=" * 60)
print("PROJECT COMPLETED")
print("=" * 60)

print("Research papers loaded:", len(papers))
print("Total document pages:", len(all_documents))
print("Total chunks created:", len(nodes))
print("Individual indexes:", len(paper_indexes))
print("Evaluation queries:", len(evaluation_results))

print("\nMulti-Document Retrieval Agent is ready!")

```

### OUTPUT:
<img width="959" height="503" alt="image" src="https://github.com/user-attachments/assets/0b511c88-5d7f-4c67-9635-20a1b3024c40" />
<img width="959" height="536" alt="image" src="https://github.com/user-attachments/assets/14db607c-112d-49fe-b161-bb7121966839" />
<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/58efd29c-6b91-4572-9ebf-4b2f71663820" />
<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/6356bf2a-b63e-41d4-b45e-c08767fab2f0" />

### RESULT:
Thus, the multidocument retrieval agent was successfully designed and implemented using LlamaIndex. It loaded and processed multiple research papers, retrieved relevant information, generated summaries, and answered questions across documents. The system demonstrated its ability to provide concise and relevant responses to different user queries using a Large Language Model.





### OUTPUT:
<img width="959" height="503" alt="image" src="https://github.com/user-attachments/assets/0b511c88-5d7f-4c67-9635-20a1b3024c40" />
<img width="959" height="536" alt="image" src="https://github.com/user-attachments/assets/14db607c-112d-49fe-b161-bb7121966839" />
<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/58efd29c-6b91-4572-9ebf-4b2f71663820" />
<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/6356bf2a-b63e-41d4-b45e-c08767fab2f0" />

### RESULT:
Thus, the multidocument retrieval agent was successfully designed and implemented using LlamaIndex. It loaded and processed multiple research papers, retrieved relevant information, generated summaries, and answered questions across documents. The system demonstrated its ability to provide concise and relevant responses to different user queries using a Large Language Model.





