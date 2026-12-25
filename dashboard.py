import streamlit as st
import plotly.express as px
from analysis import clean, explore, recommend, evaluate, FIELDS, NUM, pd

st.set_page_config(page_title='Kitapeka',layout='wide')
st.title('Kitapeka · Amazon Books')
source=st.file_uploader('CSV',type='csv')
try:
    df,q=clean(pd.read_csv(source or 'books.csv'))
except (ValueError,UnicodeError) as e:
    st.error(str(e))
    st.stop()
st.caption('Reviews are not sales. One record per book and year.')
with st.expander('Quality'):st.json(q)
for key in ['Year','Genre','Author']:
    values=st.sidebar.multiselect(key,sorted(df[key].unique()))
    if values:df=df[df[key].isin(values)]
if df.empty:st.info('No matches');st.stop()
df=df.reset_index(drop=True)
a,b,c=st.columns(3)
a.metric('Book-years',len(df));b.metric('Unique books',df.book.nunique());c.metric('Mean price',round(df.Price.mean(),2))
st.download_button('Download cleaned CSV',df[FIELDS].to_csv(index=False),'books.csv')
eda=explore(df)
for chart in [px.bar(df.Author.value_counts().head(12),title='Author appearances'),px.line(df.groupby('Year',as_index=False).Price.mean(),x='Year',y='Price',title='Mean price'),
    px.pie(df,names='Genre'),px.histogram(df,x='Price'),px.imshow(df[NUM].corr(),text_auto=True),
    px.density_heatmap(df,x='Year',y='User Rating'),px.scatter(df,x='Reviews',y='User Rating',color='Genre',hover_name='Name')]:
    st.plotly_chart(chart)
st.dataframe(df.nlargest(15,'Reviews'))
author=st.selectbox('Author profile',sorted(df.Author.unique()))
st.dataframe(df[df.Author==author])
chosen=st.multiselect('Compare',df.Name.unique(),max_selections=3)
if chosen:st.dataframe(df[df.Name.isin(chosen)])
idx=st.selectbox('Similar books',range(len(df)),format_func=lambda i:df.Name.iloc[i])
st.write(recommend(df,idx))
if st.button('Evaluate grouped price model'):
    try:st.json(evaluate(df))
    except ValueError as exc:st.warning(str(exc))
