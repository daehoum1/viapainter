"""SemArt (Web Gallery of Art) tasks: SCHOOL (10 schools with >=200 paintings) and TIMEFRAME (12 half-centuries 1301-1900).
Writes data_semart/semart_tasks.csv (one row per image: path, author, school_label, period_label) and class lists."""
import pandas as pd, json, numpy as np
R = 'data_semart/SemArt'
d = pd.concat([pd.read_csv(f'{R}/{f}', sep='\t', encoding='latin-1') for f in ['semart_train.csv', 'semart_val.csv', 'semart_test.csv']], ignore_index=True)
d['path'] = R + '/Images/' + d.IMAGE_FILE; d['author'] = d.AUTHOR.astype(str).str.strip()
schools = [s for s, n in d.SCHOOL.value_counts().items() if n >= 200 and s != 'Other']
periods = [f'{a}-{a + 49}' for a in range(1301, 1900, 50)]
d['school'] = d.SCHOOL.map({s: i for i, s in enumerate(schools)}).fillna(-1).astype(int)
d['period'] = d.TIMEFRAME.map({p: i for i, p in enumerate(periods)}).fillna(-1).astype(int)
d[['path', 'author', 'TITLE', 'school', 'period', 'SCHOOL', 'TIMEFRAME']].to_csv('data_semart/semart_tasks.csv', index=False)
json.dump({'school': schools, 'period': periods}, open('data_semart/classes.json', 'w'), indent=1)
print(len(d), 'school', schools, (d.school >= 0).sum(), 'period', periods, (d.period >= 0).sum(), 'authors', d.author.nunique())
