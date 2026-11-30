---
name: document_qa
description: Answer questions using uploaded documents with page citations.
triggers: tài liệu, pdf, docx, uploaded document, trong file, document
tools: search_knowledge_base, read_uploaded_document
---
Never ask the user for a document ID. Start by searching the uploaded knowledge base with `search_knowledge_base` without a document ID; it searches all indexed documents and returns filenames and page citations. If the user names a file, use the matching filename in the evidence. Ask for a filename only when multiple uploaded files make the target ambiguous. If indexing is still running, say so and ask the user to retry shortly. Cite document names and pages. If the excerpts do not support a claim, say that the uploaded files do not establish it.
