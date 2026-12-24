'''Query sets -> one row per (mention, gold id), with its context and the gold id resolved to ontology concept ids.'''
import polars as pl


def load_bigbio_kb(path, gold_map):
    '''
    A bigbio_kb split (parquet) as [document_id, mention_id, left, text, right, offsets, type, db_id, concept_ids].
    left and right are the rest of the document (title and abstract) around the mention. text joins a discontiguous
    mention's parts with a space; its left ends at the first part, its right starts after the last, and what lies between
    is dropped. A mention with no normalization keeps one row with a null db_id, and an id missing from gold_map (e.g.
    "-1") gets empty concept_ids, so unmapped mentions stay countable. Score by (document_id, mention_id): a mention
    with several gold ids has several rows.
    '''
    ids = gold_map.lazy().group_by("db_id").agg(concept_ids=pl.col("concept_id").sort())
    # shortcut: assumes passages sit one space apart, as in BC5CDR; if the check below fails, place them by their offsets
    doc = pl.col("passages").list.eval(pl.element().struct.field("text").list.join(" ")).list.join(" ")
    m = (pl.scan_parquet(path).select("document_id", "entities", doc=doc).explode("entities").unnest("entities")
         .collect())
    start, end = pl.col("offsets").list.first(), pl.col("offsets").list.last()
    hit = m.explode("text", "offsets").select(pl.col("doc").str.slice(start, end - start) == pl.col("text")).to_series()
    # BC5CDR itself has 4 of 29,424 parts annotated 1-2 characters off; more than a few means doc is wrong
    if hit.mean() < 0.99:
        raise ValueError(f"{(~hit).sum()} of {len(hit)} mention parts in {path} don't match the text at their offsets")
    first = pl.col("offsets").list.eval(pl.element().list.first()).list.min()
    last = pl.col("offsets").list.eval(pl.element().list.last()).list.max()
    return (m.lazy().with_columns(left=pl.col("doc").str.slice(0, first), right=pl.col("doc").str.slice(last))
            .explode("normalized", empty_as_null=True).unnest("normalized")
            .join(ids, on="db_id", how="left", maintain_order="left")
            .select("document_id", pl.col("id").alias("mention_id"), "left", pl.col("text").list.join(" "), "right",
                    "offsets", "type", "db_id", pl.col("concept_ids").fill_null(pl.lit([], pl.List(pl.Int64))))
            .collect())
