import pandas as pd 

rows = pd.read_csv('data/train.csv', header = None)
rows = rows.sample(frac = 1, random_state=123).reset_index(drop=True)

split = int(0.9 * len(rows))
train_rows = rows.iloc[:split]
val_rows = rows.iloc[split:]

assert set(train_rows[0]).isdisjoint(val_rows[0])

train_rows.to_csv('data/train_split.csv', index = False, header = False)
val_rows.to_csv('data/val.csv', index = False, header = False)

print('Training:', len(train_rows))
print('Validation:', len(val_rows))  