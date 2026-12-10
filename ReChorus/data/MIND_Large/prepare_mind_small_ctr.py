import os

from pathlib import Path

os.chdir(Path(__file__).resolve().parent)

import numpy as np
import pandas as pd
import os
import sys
import zipfile
import subprocess



from datetime import datetime, timedelta
from scipy import stats
from tqdm import tqdm
from copy import deepcopy

import json

DATASET = 'MIND_small' 
RAW_PATH = os.path.join('./', DATASET)

RANDOM_SEED = 0
NEG_ITEMS = 99

# read interaction data
interactions = []
user_freq, item_freq = dict(), dict()
for d in [os.path.join(RAW_PATH,'train'),os.path.join(RAW_PATH,'dev')]:
    file = os.path.join(d,"behaviors.tsv")
    with open(file) as F:
        for line in tqdm(F):
            line = line.strip().split("\t")
            sid, uid, time = os.path.basename(d) + '_' + line[0], line[1], line[2]
            impressions = line[4].split(" ")
            for imp in impressions:
                iid, label = imp.split("-")
                interactions.append([sid,uid,time,iid,label])
                if int(label)==1:
                    user_freq[uid] = user_freq.get(uid,0)+1
                    item_freq[iid] = item_freq.get(iid,0)+1

# 5-core filtering
select_uid, select_iid = [],[]
for u in user_freq:
    if user_freq[u]>=5:
        select_uid.append(u)
for i in item_freq:
    if item_freq[i]>=5:
        select_iid.append(i)
print("User: %d/%d, Item: %d/%d"%(len(select_uid),len(user_freq),len(select_iid),len(item_freq)))

while len(select_uid)<len(user_freq) or len(select_iid)<len(item_freq):
    select_uid = set(select_uid)
    select_iid = set(select_iid)
    user_freq, item_freq = dict(), dict()
    interactions_5core = []
    for line in tqdm(interactions):
        uid, iid, label = line[1], line[3], line[-1]
        if uid in select_uid and iid in select_iid:
            interactions_5core.append(line)
            if int(label)==1:
                user_freq[uid] = user_freq.get(uid,0)+1
                item_freq[iid] = item_freq.get(iid,0)+1
    interactions = interactions_5core
    select_uid, select_iid = [],[]
    for u in user_freq:
        if user_freq[u]>=5:
            select_uid.append(u)
    for i in item_freq:
        if item_freq[i]>=5:
            select_iid.append(i)
    print("User: %d/%d, Item: %d/%d"%(len(select_uid),len(user_freq),len(select_iid),len(item_freq)))

print("Selected Interactions: %d, Users: %d, Items: %d"%(len(interactions),len(select_uid),len(select_iid)))

# exclude illegal interactions
for i in range(len(interactions)):
    if len(interactions[i])>5:
        interactions[i] = interactions[i][:-1]

# Get timestamp
format_t = '%m/%d/%Y %I:%M:%S %p'
ts, time = [], []
for i in tqdm(range(len(interactions))):
    t = datetime.strptime(interactions[i][2],format_t)
    ts.append(t)
    time.append(t.timestamp())

# Construct 5 core results with situation context
interaction_df = pd.DataFrame(interactions,columns = ["session_id","user_id","time_str","news_id","label"])
interaction_df['time'] = time
interaction_df['timestamp'] = ts
interaction_df['hour'] = interaction_df['timestamp'].apply(lambda x: x.hour)
interaction_df['weekday'] = interaction_df['timestamp'].apply(lambda x: x.weekday())
interaction_df['date'] = interaction_df['timestamp'].apply(lambda x: x.date())

def get_time_range(hour): # according to the Britannica dictionary
    # https://www.britannica.com/dictionary/eb/qa/parts-of-the-day-early-morning-late-morning-etc
    if hour>=5 and hour<=8:
        return 0
    if hour>8 and hour<11:
        return 1
    if hour>=11 and hour<=12:
        return 2
    if hour>12 and hour<=15:
        return 3
    if hour>15 and hour<=17:
        return 4
    if hour>=18 and hour<=19:
        return 5
    if hour>19 and hour<=21:
        return 6
    if hour>21:
        return 7
    return 8 # 0-4 am

interaction_df['period'] = interaction_df.hour.apply(lambda x: get_time_range(x))
min_date = interaction_df.date.min()
interaction_df['day'] = (interaction_df.date - min_date).apply(lambda x: x.days)

CTR_PATH='../MINDSmallCTR/'
os.makedirs(CTR_PATH,exist_ok=True)

# copy interaction file, rename and re-id all features
interaction_ctr = interaction_df.copy()
interaction_ctr.rename(columns={'hour':'c_hour_c','weekday':'c_weekday_c','period':'c_period_c','day':'c_day_f',
                              'user_id':'original_user_id'},
                     inplace=True)
user2newid_ctr = dict(zip(sorted(interaction_ctr.original_user_id.unique()), 
                      range(1,interaction_ctr.original_user_id.nunique()+1)))
interaction_ctr['user_id'] = interaction_ctr.original_user_id.apply(lambda x: user2newid_ctr[x])

item2newid_ctr = dict(zip(sorted(interaction_ctr.news_id.unique()), 
                      range(1,interaction_ctr.news_id.nunique()+1)))
interaction_ctr['item_id'] = interaction_ctr['news_id'].apply(lambda x: item2newid_ctr[x])
interaction_ctr.sort_values(by=['user_id','time'],inplace=True)
interaction_ctr = interaction_ctr.reset_index(drop=True)

json.dump(user2newid_ctr,open(os.path.join(CTR_PATH,"user2newid.json"),'w'))
json.dump(item2newid_ctr,open(os.path.join(CTR_PATH,"item2newid.json"),'w'))

# Count statistics
for col in interaction_ctr.columns:
    if col in ['user_id','item_id'] or col.startswith('c_'):
        print(col, interaction_ctr[col].nunique())

# split training, validation, and test sets.
split_time1 = int(interaction_ctr.c_day_f.max()) - 1
train = interaction_ctr.loc[interaction_ctr.c_day_f<=split_time1].copy()
val_test = interaction_ctr.loc[(interaction_ctr.c_day_f>split_time1)].copy()
val_test.sort_values(by='time',inplace=True)
sessionbyTime = []
last_s = -1
for s in val_test.session_id:
    if s!=last_s:
        sessionbyTime.append(s)
        last_s = s
sessionbyTime = list(dict.fromkeys(sessionbyTime))
val = val_test.loc[val_test.session_id.isin(sessionbyTime[:len(sessionbyTime)//2])].copy()
test = val_test.loc[val_test.session_id.isin(sessionbyTime[len(sessionbyTime)//2:])].copy()

# Delete user&item in validation&test sets that not exist in training set
train_u, train_i = set(train.user_id.unique()), set(train.item_id.unique())
val_sel = val.loc[(val.user_id.isin(train_u))&(val.item_id.isin(train_i))].copy()
test_sel = test.loc[(test.user_id.isin(train_u))&(test.item_id.isin(train_i))].copy()
print("Train user: %d, item: %d"%(len(train_u),len(train_i)))
print("Validation user: %d, item:%d"%(val_sel.user_id.nunique(),val_sel.item_id.nunique()))
print("Test user: %d, item:%d"%(test_sel.user_id.nunique(),test_sel.item_id.nunique()))

# Save interaction data
select_columns = ['user_id','item_id','time','label','c_hour_c','c_weekday_c','c_period_c','c_day_f']
train[select_columns].to_csv(os.path.join(CTR_PATH,'train.csv'),sep="\t",index=False)
val_sel[select_columns].to_csv(os.path.join(CTR_PATH,'dev.csv'),sep="\t",index=False)
test_sel[select_columns].to_csv(os.path.join(CTR_PATH,'test.csv'),sep="\t",index=False)

# organize & save item metadata
item_meta_train = pd.concat([
    pd.read_csv(
        os.path.join(RAW_PATH, split, "news.tsv"),
        sep="\t", header=None
    )
    for split in ["train", "dev"]
], ignore_index=True).drop_duplicates(subset=0)
item_meta_train[1] = item_meta_train[1].fillna("unknown")
item_meta_train[2] = item_meta_train[2].fillna("unknown")
item_meta_train.columns = ['news_id','category','subcategory','title','abstract','url','title_entitiy','abstract_entity']
item_select = item_meta_train.loc[item_meta_train.news_id.isin(interaction_ctr.news_id.unique())].copy()
item_select['item_id'] = item_select.news_id.apply(lambda x: item2newid_ctr[x])
category2id = dict(zip(sorted(item_select.category.unique()),range(1,item_select.category.nunique()+1)))
subcategory2id = dict(zip(sorted(item_select.subcategory.unique()),range(1,item_select.subcategory.nunique()+1)))
item_select['i_category_c'] = item_select['category'].apply(lambda x: category2id[x])
item_select['i_subcategory_c'] = item_select['subcategory'].apply(lambda x: subcategory2id[x])
item_select[['item_id','i_category_c','i_subcategory_c']].to_csv(
    os.path.join(CTR_PATH,'item_meta.csv'),sep="\t",index=False)