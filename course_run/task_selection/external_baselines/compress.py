from .fetch import MODELS, STORE


def make_compressor(mode, tokenizer):
    if mode == "sentence-rag":
        from sentence_transformers import SentenceTransformer
        from . import rag_retriever
        model = STORE / MODELS["rag"][0].split("/")[-1]
        rag_retriever.model = SentenceTransformer(str(model), device="cuda", local_files_only=True)
        rag_retriever.tokenizer = tokenizer

        def select(row):
            query = rag_retriever.retrieve_query_fn(row["task"])(row["query"])
            return rag_retriever.retrieve_relevant_sentences(
                [row["context"]], [query], [int(row["input_tokens"] * 0.30)])[0]
    else:
        from llmlingua import PromptCompressor
        model = STORE / MODELS["lingua"][0].split("/")[-1]
        compressor = PromptCompressor(model_name=str(model), use_llmlingua2=True, device_map="cuda:0",
                                      model_config={"trust_remote_code": False})

        def select(row):
            result = compressor.compress_prompt(row["context"], rate=0.30,
                                                force_tokens=["!", ".", "\n", "?"], drop_consecutive=True)
            return result["compressed_prompt"]

    def prepare_prompt(row):
        context = select(row)
        rendered = row["template"].format(context=context, input=row["query"])
        if row.get("use_chat_template"):
            ids = tokenizer.apply_chat_template([{"role": "user", "content": rendered}],
                                                tokenize=True, add_generation_prompt=True)
            return ids, context
        return tokenizer.encode(rendered, add_special_tokens=False), context

    return prepare_prompt
