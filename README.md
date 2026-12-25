# Kitapeka · Amazon Books Analytics

[Live demo](https://navycoder70.github.io/kitapeka/?lang=en) · [Türkçe](README.tr.md) · [Review](ENGINEERING_REVIEW.md)

Explore what distinguishes repeated appearances in an annual top-50 list. The public page filters local aggregate data. The Streamlit app accepts uploads, compares books, shows author profiles, price and rating distributions, a correlation matrix and recommendations.

![Desktop](docs/desktop.png)

## Architecture

CSV → pandas validation → DuckDB aggregates → scikit-learn → Streamlit / static JSON

## Run locally

Use Python 3.12. Run `pip install -r requirements.txt`, `python analysis.py`, `python -m pytest -q`, `streamlit run dashboard.py`. The four numbered notebooks use the same functions. To run the dashboard in a container use `docker build -t kitapeka .` and `docker run -p 127.0.0.1:8501:8501 kitapeka`.

## Data and results

[Amazon Top 50 Bestselling Books 2009–2019 by sootersaalu](https://www.kaggle.com/datasets/sootersaalu/amazon-top-50-bestselling-books-2009-2019) is listed as CC0 Public Domain. The archive CSV is included as books.csv. This project does not scrape Amazon. Source fields are Name, Author, User Rating (0–5), Reviews (counts), Price (USD), Year and Genre. One cleaned row represents a normalized author/title pair in one year. Keep the first occurrence. Price IQR flags stay in the analysis.

550 raw entries yield 547 book-years, 350 normalized identities and 31 flagged prices. Nonfiction appears 309 times versus 238 fiction entries. Jeff Kinney appears 12 times across 11 years. Review counts are not sales.

The grouped price split produced MAE 7.3911 for the dummy baseline, 6.8416 for linear regression, 8.1728 for random forest and 8.1227 for gradient boosting. A separate temporal test uses unseen identities from the last two years. The models estimate same-row prices or ratings using other listed fields, which can include information unavailable before publication. No inference about becoming a bestseller is possible. Results include permutation importance, one-feature reference replacements for gradient boosting and worst errors. Title TF-IDF and four descriptive K-Means clusters are exploratory. Inspect [full results](web/results.json).

## Verification

3 tests, four notebooks and a Streamlit smoke test passed. The browser filter returned 547 cleaned rows.

Identity matching can merge editions. Only historical bestsellers are represented. Add publisher identifiers and evaluate on a broader licensed catalog.

[Mobile screenshot](docs/mobile.png)
