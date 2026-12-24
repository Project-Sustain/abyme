'''Query sets -> one row per (mention, gold id), with the gold id resolved to ontology concept ids.'''
import polars as pl


def load_bigbio_kb(path, gold_map):
    '''
    A bigbio_kb split (parquet) as [document_id, mention_id, text, offsets, type, db_id, concept_ids]. text joins a
    discontiguous mention's parts with a space. A mention with no normalization keeps one row with a null db_id, and
    an id missing from gold_map (e.g. "-1") gets empty concept_ids, so unmapped mentions stay countable.
    '''
    ids = gold_map.lazy().group_by("db_id").agg(concept_ids=pl.col("concept_id").sort())
    return (pl.scan_parquet(path).select("document_id", "entities").explode("entities").unnest("entities")
            .explode("normalized", empty_as_null=True).unnest("normalized")
            .join(ids, on="db_id", how="left", maintain_order="left")
            .select("document_id", pl.col("id").alias("mention_id"), pl.col("text").list.join(" "), "offsets", "type",
                    "db_id", pl.col("concept_ids").fill_null(pl.lit([], pl.List(pl.Int64))))
            .collect())
