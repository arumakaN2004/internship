# myRAG

## arXiv query search

Pass a query directly to `search_papers.py`. Search results are resolved to
Semantic Scholar CorpusIds and saved as JSONL records containing the query and
its matching `corpusId`. arXiv searches use the `arxiv` Python library:

```sh
python -m src.dataloader.search_papers "large language model retrieval"
```

By default, records are written to `data/papers.jsonl`. Use `--output-dir`,
`--filename`, or `--arxiv-max-results` to change the output location or result
limit. The Python search and query-transformation helpers accept one query per
call. The unified pipeline uses `--batch-size` to control question batching:
`--batch-size 1` (the default) performs online, per-question processing, while
values of 2 or more batch questions together for abstract and full-text
retrieval. The dedicated batch and online entry points remain available for
compatibility.

Query transformation and arXiv search can also run as separate tasks. First
transform the questions into a JSONL file containing `question`,
`transformed_query`, and a 1-based `question_index`, then search that file:

```sh
uv run python -m src.dataloader.transform_queries \
  --questions data/questions.jsonl \
  --output data/transformed_queries.jsonl
uv run python -m src.dataloader.search_papers \
  --queries data/transformed_queries.jsonl \
  --output data/papers.jsonl \
  --arxiv-max-results 5
```

To run `generate_previous` using those saved search results without repeating
query transformation or arXiv search, pass the same questions file and
`--skip-search`:

```sh
uv run python -m src.generate_previous \
  --questions data/questions.jsonl \
  --papers data/papers.jsonl \
  --skip-search
```

The full-text pipeline runs from `src.generate_full_text` alone. By default it
retrieves 100 arXiv search results, ranks their arXiv API abstracts, retrieves
S2AG references for the top 100, and reranks the arXiv papers together with
reference papers using their abstracts. `--ranking-top-k` sets how many papers
from this final ranking are used. `--batch-size 1` processes one question at a
time; values of 2 or more batch questions for abstract ranking and full-text
retrieval. The same pipeline handles both modes and generates an answer for
each question. It saves transformed queries to
`data/transformed_queries.jsonl` by default. Use `--skip-query-transform` to
load them from that file, or `--transformed-queries PATH` to select another
file. Use `--skip-search` to load existing arXiv results from `--papers`
instead of transforming queries or searching:

```sh
uv run python -m src.generate_full_text \
  --questions data/questions.jsonl \
  --papers data/papers.jsonl \
  --skip-search
```

When both skip options are provided, saved search results supply the
transformed queries.
The `generate_previous` pipeline reuses one local vLLM model for query
transformation and answer generation. `--model-name`, `--temperature`,
`--max-new-tokens`, `--max-model-len`, `--max-num-seqs`, and
`--gpu-memory-utilization` configure both stages. GPU memory utilization must
be greater than 0 and at most 1; if omitted, vLLM's default is used.
Temperature and token-limit defaults are shared with `RAGConfig`.
The `generate_full_text` and `generate_snippets` entry points use the same
default vLLM model as `RAGConfig`; passing `--model-name` selects the model
shared by query transformation and answer generation. The full-text pipeline
also passes its model-length and sampling options to both stages.
The previous and full-text pipelines process GROBID documents sequentially by
default; set `--grobid-batch-size N` to submit up to `N` PDFs concurrently,
independently of the question and embedding `--batch-size`.

```sh
python -m src.generate_full_text --batch-size 1 --verbose
python -m src.generate_full_text --batch-size 8 --verbose
```

Use `--gpu N` with `scripts/generate.sh` to select a physical GPU by index:

```sh
bash scripts/generate.sh previous --gpu 1
```

The Python entry points also accept `--gpu N` directly. The selected physical
GPU is exposed to the process as `cuda:0`.

## Prompt augmentation and generation

`src/RAG_generator.py` accepts one query, a list of documents, and an embedding
model. It uses semantic chunking based on adjacent-sentence embedding
similarity, selects the top-k chunks by cosine similarity, and generates an
answer locally with Transformers. The default language model is
`Qwen/Qwen2.5-1.5B-Instruct`; it is downloaded from Hugging Face on first use
unless already cached. Pass `--model-name` or set `RAGConfig.model_name` to
choose another compatible local model.

For the complete retrieval-and-generation process from Python:

```python
from pathlib import Path

from src.RAG_generator import RAGConfig, generate_response
from src.model import AcademicEmbeddingModel

documents = [
    {"source": "paper-a", "text": "The full text of the first document ..."},
    {"source": "paper-b", "text": "The full text of the second document ..."},
]
embedding_model = AcademicEmbeddingModel.from_checkpoint("snap")
result = generate_response(
    "Summarize the main finding.",
    documents,
    embedding_model,
    config=RAGConfig(),
    top_k=5,
    min_sentences_per_chunk=3,
    max_sentences_per_chunk=8,
    similarity_threshold=0.45,
    output_path=Path("generate_result/generated_answers.jsonl"),
)
print(result.answer)
```

Documents may be strings or mappings with a `text` or `full_text` field.
Mappings can include a `source` label. The semantic splitter groups adjacent
sentences and starts a new chunk when their cosine similarity falls below the
threshold or the maximum sentence count is reached.

`RAGGenerator.generate` is also available for calls that already have selected
chunks:

```python
from src.RAG_generator import RAGConfig, RAGGenerator

rag = RAGGenerator(RAGConfig())
result = rag.generate(
    "Summarize the main finding.",
    [
        {"source": "paper-a", "text": "The study found ..."},
        "A second supporting passage.",
    ],
)
print(result.answer)
```

The local model runs on CUDA when available and otherwise on CPU. The CLI
accepts JSONL documents with a `text` or `full_text` field and a compatible
embedding checkpoint:

```sh
python -m src.RAG_generator \
  --prompt "Summarize the main finding." \
  --documents data/documents.jsonl \
  --checkpoint snap \
  --top-k 5 \
  --min-sentences-per-chunk 3 \
  --max-sentences-per-chunk 8 \
  --similarity-threshold 0.45
```

Before generation, the local generator prints the number of input tokens sent
to the language model, including the system prompt and chat template. Set
`--max-input-tokens` to truncate prompts to a chosen maximum. For example, the
test shell script forwards the option to its selected pipeline:

```sh
scripts/test.sh previous --max-input-tokens 4096
```

The test script accepts `previous`, `full_text`, or `snippets`, runs the
corresponding Python module with `uv run python -m` so package-relative imports
work, and saves output to a timestamped log under `logs/generate/`. `uv run`
installs the project's locked dependencies when needed. It passes the same
Python arguments for each choice.

The option is also available on `src/RAG_generator.py` and the other retrieval
pipelines. If omitted, input prompts are not truncated by this option.

The selected chunks are passed to the generator with their source labels; the
embedding vectors themselves are not added to the prompt. Each run appends a
JSONL record containing the question and answer to
`generate_result/generated_answers.jsonl`. Pass `--output PATH` to choose another file.

## Local QA generation

`src/QA_generator.py` uses vLLM to generate QA pairs locally. Pass
`--quantization awq` to load an AWQ-quantized checkpoint:

```sh
uv run python -m src.QA_generator \
  --model-name "Qwen/Qwen2.5-1.5B-Instruct-AWQ" \
  --quantization awq
```

The selected model must be an AWQ-quantized checkpoint; AWQ does not quantize
an unquantized model during loading.
If `--quantization` is omitted, no in-flight quantization is requested and
vLLM's default model-loading behavior is unchanged.
Use `--start-chunk N` to begin at the zero-based record index `N` in the input
JSONL file (for example, `--start-chunk 100` skips the first 100 chunks).
Existing QA output is still used to skip records that have already been
generated. `--max-input-length N` sets the maximum token count for each complete
prompt, including the instructions; chunks whose prompts exceed the limit are
skipped without a generation request. The default limit is 1024 tokens.

The previous OpenAI-compatible implementation remains available as
`src/RAG_generator_API.py`, including retry/backoff settings. Set `OPENAI_API_KEY`
before running it; `OPENAI_BASE_URL` or `--base-url` can select another
compatible endpoint. Its CLI is `python -m src.RAG_generator_API`.

`src/QA_generator_API` also supports Hugging Face Inference Providers. Set an
Hugging Face token with permission to call Inference Providers in `HF_TOKEN`,
then choose a model available through the router:

```sh
HF_TOKEN=... uv run python -m src.QA_generator_API \
  --provider huggingface \
  --model-name "Qwen/Qwen3.5-397B-A17B:scaleway"
```

The Hugging Face provider uses `https://router.huggingface.co/v1` by default.
Override it with `--base-url` or `HF_BASE_URL`. `--api-key` can be used instead
of `HF_TOKEN`. OpenAI remains the default provider and continues to use
`OPENAI_API_KEY` and `OPENAI_BASE_URL`.

`src/QA_generator_API` also supports OpenRouter. Set `OPENROUTER_API_KEY` and
choose an OpenRouter model:

```sh
OPENROUTER_API_KEY=... uv run python -m src.QA_generator_API \
  --provider openrouter \
  --model-name "openai/gpt-4o-mini"
```

OpenRouter uses `https://openrouter.ai/api/v1` by default. Override it with
`--base-url` or `OPENROUTER_BASE_URL`. `OPENROUTER_HTTP_REFERER` and
`OPENROUTER_APP_TITLE` optionally set OpenRouter attribution headers.

## Semantic Scholar retrieval details

The `generate_previous` and `generate_full_text` pipelines accept separate
`--ranking-top-k` and `--generation-top-k` options. The first selects papers by
abstract similarity; the second controls how many chunks are retrieved for
answer generation. The legacy `--top-k` option remains an alias for
`--ranking-top-k`.

The `data/question_top_k_papers.jsonl` output stores the query's final top-k
papers with their title, abstract, cosine similarity to the query, and source
type (`arxiv` or `reference`). The `generate_full_text` pipeline gets initial
abstracts directly from arXiv search results, then uses S2AG abstracts to
rerank their cited papers together with the initial top 100 arXiv results.

The `src.generate_previous.generate_previous_online` pipeline resolves the arXiv search results to
Semantic Scholar CorpusIds and retrieves citation metadata for those papers.
The search JSONL includes the results and their available citation records;
abstract ranking still selects from the arXiv search results.

`src/dataloader/get_from_S2.py` provides Semantic Scholar retrieval helpers:
`get_corpus_id_from_arxiv` resolves arXiv IDs to CorpusIds,
`get_reference_corpus_ids` retrieves cited-paper CorpusIds, `get_abstract`
retrieves S2AG abstracts, and `get_papers_full_text` retrieves full text from
S2ORC. Retrieved full texts are cached in `data/S2ORC_dataset.parquet`; cached
papers are reused, and an existing S2ORC parquet dataset in that location is
searched before any dataset scan. DuckDB reads and writes this Parquet cache.
Only uncached papers require the Datasets API.
The `src.generate_previous` pipeline downloads PDFs for the selected arXiv
papers and extracts their body text with GROBID. By default, GROBID is expected
at `http://grobid:8070`; use `--grobid-url`, `--grobid-timeout`, and
`--grobid-retries` to configure the connection. TEI and extracted text are
saved under `data/selected_papers/`. The `generate_full_text` pipeline also
uses GROBID for selected arXiv papers and S2ORC for selected reference papers.
Uncached S2ORC papers require `SEMANTIC_SCHOLAR_API_KEY`.
`download_paper_pdf(corpus_id)` remains available as a separate helper to
retrieve the S2AG `openAccessPdf.url` and save a PDF as
`data/search_results/<corpus_id>.pdf`. `get_paper_info` and
`get_papers_info` remain available as lower-level metadata helpers. Pass
`verbose=True` to enable progress and metadata output; the pipeline accepts
`--verbose`:

```sh
python -m src.generate_previous --batch-size 1 --verbose
python -m src.generate_previous --batch-size 8 --verbose
```

The same model generation settings are used for query transformation and
answer generation:

```sh
python -m src.generate_previous \
  --model-name "Qwen/Qwen3-8B-AWQ" \
  --temperature 0.2 \
  --max-new-tokens 512 \
  --max-model-len 8192 \
  --max-num-seqs 4 \
  --max-input-tokens 4096
```

After retrieving and splitting the top-ranked papers' full text, this pipeline
embeds the chunks with the same checkpoint used for abstract ranking and calls
`generate_response` once per question, reusing its embedding and only its
ranked papers' chunks. `--batch-size 1` processes each question independently;
larger values group questions for abstract ranking and full-text retrieval.
The pipeline uses the local model from `src.RAG_generator` by default. The embedded
chunks and generated answers are written to
`data/embedded_full_text_chunks.jsonl` and `generate_result/generated_answers.jsonl`;
use `--embedded-chunks` and `--generation-output` to change those paths.

## Quantized model training and loading

Install the optional BitsAndBytes and PEFT dependencies:

```sh
uv sync --extra quantization
```

Training remains full precision by default. To train LoRA adapters on a
quantized model, run `src/train.py` with `--quantization 8bit` or
`--quantization 4bit`; quantized training requires a compatible CUDA device.
The LoRA defaults are rank 8, alpha 16, and dropout 0.1, configurable with
`--lora_r`, `--lora_alpha`, and `--lora_dropout`.
Set the training batch size with `--batch-size N` (or `--batch_size N`); when
using `scripts/train.sh`, set `BATCH_SIZE=N` (default: 32).

`src/test_model.py` loads checkpoints without quantization by default. Choose
`--quantization 8bit` or `--quantization 4bit` to load a checkpoint in the
corresponding BitsAndBytes format. Quantized loading requires a compatible
device and the optional dependencies above.

## RAG evaluation metrics

`src.metric` provides async wrappers around Ragas' faithfulness, answer
relevance, and context relevance metrics. Pass Ragas modern LLM and embedding
instances to the functions; the metrics return a score from 0 to 1:

```python
from src.metric import (
    calculate_answer_relevance,
    calculate_context_relevance,
    calculate_faithfulness,
)

faithfulness = await calculate_faithfulness(
    user_input="When was Einstein born?",
    response="Einstein was born in 1879.",
    retrieved_contexts=["Einstein was born on March 14, 1879."],
    llm=ragas_llm,
)
answer_relevance = await calculate_answer_relevance(
    user_input="When was Einstein born?",
    response="Einstein was born in 1879.",
    llm=ragas_llm,
    embeddings=ragas_embeddings,
)
context_relevance = await calculate_context_relevance(
    user_input="When was Einstein born?",
    retrieved_contexts=["Einstein was born on March 14, 1879."],
    llm=ragas_llm,
)
```

Create `ragas_llm` and `ragas_embeddings` using Ragas' `llm_factory` and
`embedding_factory` for the provider and model you use.

To score QA JSONL files in `generate_result/`, run:

```sh
OPENAI_API_KEY=... uv run python -m src.eval
```

The evaluator reads each `*.jsonl` file in the directory and writes per-record
scores to `generate_result/metrics.jsonl`. It accepts `question` and `answer` fields;
records with a `retrieved_contexts`, `contexts`, `context`, or `chunks` field
also receive faithfulness and context relevance scores. When a record has no
context, those two scores are left as `null` and excluded from their averages.
Use `--input-dir`, `--output`, `--llm-model`, `--embedding-model`, or
`--base-url` to configure the run. `OPENAI_BASE_URL` can also set the API base
URL for an OpenAI-compatible service.