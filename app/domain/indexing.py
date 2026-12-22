"""The indexing queue's wire contract, shared by the web app (producer) and the worker.

Messages carry ids only, as strings: `index_document(workspace_id=..., document_id=...)`.
"""

INDEX_DOCUMENT_TASK = "index_document"
INDEXING_QUEUE = "indexing"
