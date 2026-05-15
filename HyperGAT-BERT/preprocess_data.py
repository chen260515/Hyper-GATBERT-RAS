import pandas as pd

df = pd.read_csv('train.tsv', sep='\t')

train_ratio = 0.8

df_essay_list = df[['EssaySet', 'Score1', 'EssayText']].groupby('EssaySet')
# 按照科目遍历
for essaySet, df_essay in df_essay_list:
    # 按照不同分数汇聚
    df_score_list = df_essay.groupby('Score1')
    df_corpus = pd.DataFrame(data=None, columns=['EssayText'])
    df_labels = pd.DataFrame(data=None, columns=['class', 'Score1'])
    for score, df_score in df_score_list:
        df_score = df_score[df_score["EssayText"].str.len() > 20]
        # 打乱数据
        df_score_shuffle = df_score.sample(frac=1.0).reset_index(drop=True)
        text_nums = df_score_shuffle.shape[0]
        df_score_shuffle["class"] = "train"
        df_score_shuffle.loc[int(text_nums * train_ratio):, "class"] = "test"
        df_corpus = pd.concat([df_corpus, df_score_shuffle[["EssayText"]]], ignore_index=True)
        df_labels = pd.concat([df_labels, df_score_shuffle[["class", "Score1"]]], ignore_index=True)
    df_corpus.to_csv(f"../data/{essaySet}_corpus.txt", index=False, header=False)
    df_labels.to_csv(f"../data/{essaySet}_labels.txt", header=False, sep='\t')