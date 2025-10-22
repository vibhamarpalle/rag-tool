from fastmcp import FastMCP
from MagmaUtility import execute_toolchain
import json

app = FastMCP()


@app.tool
def rag_toolchain(query: str) -> dict:
    """
    Executes the RAG toolchain using MagmaUtility and returns the generated answer and context.
    """
    input_data = {"query": query}
    config_id = 'rag_toolchain'

    config = {
        "output_field_mapping": {
            "keys": ["generated_answer", "context"]
        },
        "retrievers": {
            "retriever_defs": [
                {
                    "$ref_config_id": "milvus_retriever_watsonx",
                    "retrieval_parameters": {
                        "collections": [
                            {"collection_name": "ibm_docs_slate"}
                        ]
                    }
                }
            ]
        }
    }

    # 🔹 Run Magma RAG toolchain
    result = execute_toolchain(
        env='dev',
        toolchain='rag',
        input=input_data,
        config_id=config_id,
        config=config,
        verbose=False
    )

    # 🔹 Extract and clean up
    generated_answer = ""
    context = ""
    if isinstance(result, dict):
        generated_answer = result.get("generated_answer", "")
        context = result.get("context", "")

    return {
        "generated_answer": generated_answer,
        "context": json.dumps(context) if not isinstance(context, str) else context
    }


if __name__ == "__main__":
    app.run()
