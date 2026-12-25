# Engineering review

## Findings and changes

Repeated book-year entries could leak across random row splits. Added normalized identity grouping, temporal holdout, schema checks and IQR flags.

## Design decisions

CSV → pandas validation → DuckDB aggregates → scikit-learn → Streamlit / static JSON

Explore what distinguishes repeated appearances in an annual top-50 list. The public page filters local aggregate data. The Streamlit app accepts uploads, compares books, shows author profiles, price and rating distributions, a correlation matrix and recommendations.

## Verified locally

3 tests, four notebooks and a Streamlit smoke test passed. The browser filter returned 547 cleaned rows. Desktop, tablet and mobile browser checks used 1300, 820 and 375 pixel widths in English and Turkish. Docker was unavailable locally.

## Limitations and next steps

Identity matching can merge editions. Only historical bestsellers are represented. Add publisher identifiers and evaluate on a broader licensed catalog.
