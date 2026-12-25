"""Reproducible bestseller analysis. One record represents one book-year."""
import json
import logging
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
FIELDS = ['Name','Author','User Rating','Reviews','Price','Year','Genre']
NUM = FIELDS[2:6]


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    if not set(FIELDS).issubset(raw.columns):
        raise ValueError("Expected " + ", ".join(FIELDS))
    df = raw[FIELDS].copy()
    for c in ['Name','Author','Genre']:
        df[c] = df[c].astype('string').str.replace(r'\s+', ' ',regex=True).str.strip().replace('',pd.NA)
    for c in NUM:
        df[c] = pd.to_numeric(df[c],errors='coerce').replace([np.inf,-np.inf],np.nan)
    missing = df.isna().sum().to_dict()
    valid = df.notna().all(axis=1) & df.Year.between(1900,2100) & df['User Rating'].between(0,5) & (df.Price>=0) & (df.Reviews>=0) & (df.Year%1==0) & (df.Reviews%1==0)
    invalid = int((~valid).sum())
    df = df[valid].copy()
    if df.empty: raise ValueError('No valid rows')
    df['Author'] = df.groupby(df.Author.str.casefold()).Author.transform('first')
    df['book'] = (df.Author+' | '+df.Name).str.casefold().str.replace(r'[^\w]+',' ',regex=True).str.strip()
    dup = df.duplicated(['book','Year'])
    df = df.loc[~dup].reset_index(drop=True)
    low,high = df.Price.quantile([.25,.75])
    df['outlier'] = ~df.Price.between(low-1.5*(high-low),high+1.5*(high-low))
    return df,dict(missing=missing,invalid=invalid,duplicate=int(dup.sum()),outliers=int(df.outlier.sum()))


def explore(df: pd.DataFrame) -> dict:
    with duckdb.connect() as db:
        db.register('books',df)
        def rows(sql): return db.execute(sql).fetchall()
        return dict(authors=rows('SELECT Author,count(*) n,count(distinct Year) y FROM books GROUP BY Author ORDER BY n DESC,Author LIMIT 10'),
            returning=rows('SELECT Name,Author,count(distinct Year) y FROM books GROUP BY Name,Author HAVING y>1 ORDER BY y DESC,Name LIMIT 10'),
            annual=rows('SELECT Year,round(avg(Price),2) FROM books GROUP BY Year ORDER BY Year'),
            genres=rows('SELECT Genre,count(*),round(avg(Price),2) FROM books GROUP BY Genre ORDER BY Genre'),
            most_reviewed=rows('SELECT Name,max(Reviews) FROM books GROUP BY Name ORDER BY 2 DESC LIMIT 5'),
            correlation=df[NUM].corr().round(4).to_dict())


def split(df: pd.DataFrame, temporal=False):
    if temporal:
        cutoff=df.Year.max()-1
        train=df.Year<cutoff
        return np.flatnonzero(train),np.flatnonzero(~train & ~df.book.isin(df.book[train]))
    return next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(df,groups=df.book))


def evaluate(df: pd.DataFrame,target='Price',temporal=False) -> dict:
    a,b=split(df,temporal)
    assert not set(df.book.iloc[a]) & set(df.book.iloc[b])
    if len(a)<10 or len(b)<3: raise ValueError('Insufficient distinct books')
    # Same-row descriptive estimates. Never feed a book identifier to the model.
    features=['Genre','Year','Reviews','User Rating' if target=='Price' else 'Price']
    x,y=df[features],df[target]
    prep=ColumnTransformer([('genre',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['Genre']),('numbers',StandardScaler(),features[1:])])
    models=[DummyRegressor(),LinearRegression(),RandomForestRegressor(n_estimators=80,random_state=SEED),GradientBoostingRegressor(random_state=SEED)]
    scores={}
    for model in models:
        fit=make_pipeline(prep,model).fit(x.iloc[a],y.iloc[a])
        pred=fit.predict(x.iloc[b])
        scores[type(model).__name__]=dict(mae=round(mean_absolute_error(y.iloc[b],pred),4),rmse=round(root_mean_squared_error(y.iloc[b],pred),4),r2=round(r2_score(y.iloc[b],pred),4))
    imp=permutation_importance(fit,x.iloc[b],y.iloc[b],random_state=SEED,scoring='neg_mean_absolute_error')
    worst=np.argsort(abs(y.iloc[b].to_numpy()-pred))[-3:]
    probe=x.iloc[b[:1]].copy()
    base=float(pred[0])
    effects={}
    for col in features:
        alt=probe.copy()
        alt[col]=x.iloc[a][col].mode()[0] if col=='Genre' else x.iloc[a][col].median()
        effects[col]=round(base-float(fit.predict(alt)[0]),4)
    return dict(train=len(a),test=len(b),scores=scores,gradient_importance=dict(zip(features,imp.importances_mean.round(5).tolist())),
        example=dict(name=df.Name.iloc[b[0]],estimate=base,change_vs_reference=effects),
        largest_errors=[[df.Name.iloc[b[j]],float(y.iloc[b[j]]),float(pred[j])] for j in worst])


def recommend(df: pd.DataFrame, index:int=0) -> list:
    corpus=df.Name+' '+df.Author+' '+df.Genre
    matrix=TfidfVectorizer(ngram_range=(1,2)).fit_transform(corpus)
    sim=(matrix@matrix[index].T).toarray().ravel()
    order=df.iloc[np.argsort(-sim)]
    return order[order.book!=df.book.iloc[index]].drop_duplicates('book').Name.head(5).tolist()


def cluster(df):
    return KMeans(n_clusters=4,n_init=10,random_state=SEED).fit_predict(StandardScaler().fit_transform(df[NUM]))


if __name__=='__main__':
    logging.basicConfig(level=logging.INFO)
    df,q=clean(pd.read_csv('books.csv'))
    df['cluster']=cluster(df)
    out=dict(quality=q,count=len(df),unique=df.book.nunique(),eda=explore(df),similar=recommend(df),
             price=evaluate(df),rating=evaluate(df,'User Rating'),temporal=evaluate(df,temporal=True))
    Path('web/results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    df.to_json('web/books.json',orient='records',force_ascii=False)
    df[FIELDS].to_csv('clean.csv',index=False)
    logging.info((len(df),out['unique'],q,out['price']['scores'],out['eda']['authors'][0],out['eda']['genres']))
