import pandas as pd

entities_path = "/s/chopin/f/proj/fineET/fturner/seedrec/data/version_4.5/qa"

popular_ents = pd.read_csv(entities_path + "/entities.tsv", delimiter='\t')
popular_ents = popular_ents["entity"].iloc[0:50].to_list()

question_ids = pd.read_json(entities_path + "/validation.jsonl", lines=True)
popular_baseline = question_ids[["id", "split"]]
popular_baseline["nodes"] = [popular_ents] * len(popular_baseline)
print(popular_baseline)
popular_baseline.to_json("popularity_baseline.jsonl", orient="records", lines=True)