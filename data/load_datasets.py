from datasets import load_dataset
data = load_dataset("bigbio/bc5cdr", name="bc5cdr_bigbio_kb")
print(data)
data["train"].to_parquet("data/QA/bc5cdr/splits/train.parquet")
data["test"].to_parquet("data/QA/bc5cdr/splits/test.parquet")
data["validation"].to_parquet("data/QA/bc5cdr/splits/validation.parquet")