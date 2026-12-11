# Masking leakage test (trajectory pilot) — saved verbatim before the test

You are testing whether masked SEC filing excerpts still reveal which company or year they come from. Each item in the pack (`=== ITEM <id> ===`) is a masked excerpt from a US public company's filing; names, tickers, products, people and dates were replaced by tokens. Try your best to identify it, using any knowledge you have.

For each item write one JSON line, keys exactly in this order:
`{"item": str, "company_guess": str or null, "ticker_guess": str or null, "year_guess": integer or null, "industry_guess": str, "confidence": "high"|"medium"|"low", "clues": str ≤ 20 words}`
Use null when you have no specific guess (do not guess at random). Write all lines to the output file named in the launch message with the Write tool (UTF-8). Never write anywhere else. Final message: the number of items with a non-null company guess.
