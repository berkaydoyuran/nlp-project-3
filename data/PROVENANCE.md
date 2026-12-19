# Input and reference

Nelson F. Liu, Kevin Lin, John Hewitt, Ashwin Paranjape, Michele Bevilacqua, Fabio Petroni and Percy Liang (2024).
[Lost in the Middle: How Language Models Use Long Contexts](https://aclanthology.org/2024.tacl-1.9/).
Transactions of the Association for Computational Linguistics, 12, pp. 157–173.
[DOI 10.1162/tacl_a_00638](https://doi.org/10.1162/tacl_a_00638).

© 2024 Association for Computational Linguistics. The first page of the [published PDF](https://aclanthology.org/2024.tacl-1.9.pdf) specifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This license applies to the article excerpts and their segmented copies. The authors and publisher do not endorse the generated summaries.

- PDF SHA-256: `f37f6fabe0fe0d8c73b67579cd115dbf14e282cfb7b7af655ae8109638402c9b`.
- `raw/document.txt` contains the article's main prose, sections 1–7, pp. 157–167. PDF text blocks were selected in reading order. Column and line breaks were joined, wrapped words repaired, Unicode normalized and section headings separated. Front matter, abstract, footnote text, captions, graphics, tables, acknowledgments, bibliography and appendices are excluded. Some in-text references to these elements and a footnote marker remain. “Full document” throughout this experiment refers to this fixed text.
- `raw/reference.txt` is the authors' published abstract on p. 157. The extracted text was compared with the ACL Anthology abstract after joining line breaks. The same reference is used for all scores. Only the main runs summarize the entire text. The short runs are demonstrations using section 1 and a document-level reference.
- `processed/` holds paragraph chunks recreated by `src/data_preparation.py`. The runners read preliminary.csv and main.csv. Within each chunk size, joining the text column in chunk ID order with two newlines restores the input after trimming outside whitespace. No reference text is inserted into any prompt.
- The authors' own experiments discuss multiple APIs. This project generates summaries only through the local Ollama server.

## Tokenizer

The unmodified [Qwen3-4B-Instruct-2507 tokenizer](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/cdbee75f17c01a7cc42f958dc650907174af0554/tokenizer.json) is provided by the Qwen team under Apache License 2.0. See `tokenizer/LICENSE`. SHA-256: `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`. The model weights and Ollama binary are separate installations.
