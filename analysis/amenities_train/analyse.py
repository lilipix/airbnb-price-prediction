from pathlib import Path
import pandas as pd,numpy as np,json,re
from collections import Counter
from sklearn.model_selection import GroupShuffleSplit
out=Path(__file__).resolve().parent
path=out.parents[1]/'data/airbnb_clean.csv.gz'
ids=pd.read_csv(path,usecols=['id'])
idx=next(GroupShuffleSplit(n_splits=1,test_size=.30,random_state=42).split(ids,groups=ids.id))[0]
d=pd.read_csv(path,usecols=['id','ville','date_snapshot','amenities','price','room_type','accommodates']).iloc[idx].copy()
assert (len(d),d.id.nunique())==(123115,61203)
def parse(value):
    try:
        data=json.loads(value)
    except (TypeError,ValueError):
        return None
    if not isinstance(data,list) or not all(isinstance(s,str) for s in data):return None
    return data
a=d.amenities.map(parse)
print('missing invalid',d.amenities.isna().sum(),a.isna().sum())
assert a.notna().all()
d['items']=a.map(lambda x:frozenset(s.strip() for s in x if s.strip()))
d['count']=d['items'].map(len)
print('duplicate entries', (d['count']!=a.map(len)).sum(),'empty',(d['count']==0).sum(),'change',d.groupby('id')['items'].nunique().gt(1).sum(),'repeated',d.id.duplicated().groupby(d.id).max().sum())
u=d.sort_values('date_snapshot').drop_duplicates('id',keep='last').reset_index(drop=True)
print(u['count'].describe(), 'empty',(u['count']==0).sum(), 'all',d['count'].describe())
print(u.groupby('ville')['count'].describe())
counter=Counter(s for row in u['items'] for s in row)
print(len(counter),counter.most_common(35))
# Les règles correspondent aux libellés complets ou à des variantes précises.
rules={
'has_ac':r'(?:(?:central|portable) )?air conditioning|ac - split type ductless system',
'has_dishwasher':'dishwasher',
'has_dryer':r'(?:(?:free|paid) )?dryer(?: .*|$)',
'has_balcony':r'(?:(?:private|shared) )?patio or balcony',
'has_elevator':'elevator',
'has_bathtub':'bathtub',
'has_workspace':'dedicated workspace',
'has_pool':r'(?:(?:private|shared) )?(?:(?:indoor|outdoor) )?pool(?: - .*|$)',
'has_free_parking':r'free (?:parking|parking garage|parking lot|carport|driveway parking|residential garage) on premises.*',
'has_outdoor_dining':'outdoor dining area',
'has_hot_tub':r'(?:(?:private|shared) )?hot tub(?: - .*|$)',
'has_oven':'oven',
'has_self_checkin':'self check-in'
}
labels={s for row in d['items'] for s in row}
matches={key:{s for s in labels if re.fullmatch(pattern,s.lower())} for key,pattern in rules.items()}
pd.DataFrame([(k,x) for k,v in matches.items() for x in sorted(v)],columns=['variable','libelle']).to_csv(out/'correspondances.csv',index=False)
cities=['bordeaux','lyon','paris','pays-basque']
def compare(frame):
    from collections import defaultdict
    rows=[]
    all_labels=sorted({s for row in frame['items'] for s in row})
    for city in ['Ensemble',*cities]:
        part=(frame if city=='Ensemble' else frame[frame.ville==city]).sort_values('price')
        prices=part.price.to_numpy()
        total=len(prices)
        positions=defaultdict(list)
        for i,items in enumerate(part['items']):
            for item in items:positions[item].append(i)
        def record(key,index,kind):
            indices=np.asarray(index,dtype=int)
            size=len(indices)
            remaining=total-size
            yes=np.median(prices[indices]) if size else np.nan
            no=np.nan
            if remaining:
                # Dans les prix triés, sauter les rangs des logements équipés.
                ranks=np.array([(remaining-1)//2,remaining//2])
                skip=np.searchsorted(indices-np.arange(size),ranks,side='right')
                no=prices[ranks+skip].mean()
            rows.append([kind,key,city,size,remaining,100*size/total,yes,no,yes-no])
        for item in all_labels:record(item,positions.get(item,[]),'brut')
        for key,values in matches.items():
            idx=sorted({i for s in values for i in positions.get(s,[])})
            record(key,idx,'groupe')
    return pd.DataFrame(rows,columns=['type','equipement','zone','avec','sans','presence_pct','mediane_avec_eur','mediane_sans_eur','ecart_eur'])
for frame,name in [(u,'logements'),(d,'observations')]:
    res=compare(frame)
    res.round(4).to_csv(out/(name+'.csv'),index=False)
    top=res.query("zone=='Ensemble' and type=='brut'").nlargest(30,'avec')
    top.round(3).to_csv(out/('top30_'+name+'.csv'),index=False)
    print(name)
    print(res.query("type=='groupe' and zone=='Ensemble'").round(2).to_string(index=False))
    print(res.query("type=='groupe'").pivot(index='equipement',columns='zone',values='ecart_eur').round(1))
    frame[['id','ville','date_snapshot','count']].rename(columns={'count':'nb_equipements'}).to_csv(out/('nombre_'+name+'.csv'),index=False)
sample=u[u['count'].between(4,8)].sample(4,random_state=42)
sample[['ville','date_snapshot','amenities']].to_csv(out/'exemples.csv',index=False)
print(sample.amenities.tolist())
# Comparer les logements de même capacité, type de chambre, ville et mois.
rows=[]
for key,values in matches.items():
    flag=u['items'].map(lambda x:not x.isdisjoint(values))
    group=u.groupby(['ville','room_type','accommodates',u.date_snapshot.str[:7],flag.rename('avec')]).price.agg(['size','median']).unstack()
    group=group[group['size'].min(axis=1,skipna=False)>=20]
    gap=group['median'][True]-group['median'][False]
    rows.append([key,len(group),int((gap>0).sum()),gap.median(),group['size'].sum().sum()])
    for city,part in u.groupby('ville'):
        row=pd.read_csv(out/'logements.csv').query("zone==@city and equipement==@key").iloc[0]
        for mask,col in [(flag,'mediane_avec_eur'),(~flag,'mediane_sans_eur')]:
            assert np.isclose(part.price[mask.loc[part.index]].median(),row[col],equal_nan=True)
check=pd.DataFrame(rows,columns=['variable','groupes','ecart_positif','mediane_ecarts_eur','logements_comparés'])
check.round(3).to_csv(out/'groupes_comparables.csv',index=False)
print(check.to_string(index=False))
