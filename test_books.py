import analysis as lab
import pandas as pd
import pytest

raw=pd.read_csv('books.csv')
def test_schema():
    with pytest.raises(ValueError): lab.clean(raw.drop(columns=['Genre']))
def test_clean():
    df,q=lab.clean(pd.concat([raw,raw.head(1)]))
    assert q['duplicate']>=1
    assert df.Price.min()>=0
    assert df.Name.iloc[0] not in lab.recommend(df)
def test_separation():
    df,_=lab.clean(raw)
    for temporal in [False,True]:
        a,b=lab.split(df,temporal)
        assert not set(df.book.iloc[a])&set(df.book.iloc[b])
        if temporal: assert df.Year.iloc[a].max()<df.Year.iloc[b].min()
