# CSV Q&A Agent

**Ask a CSV a question in plain English. A model writes the pandas, the code
runs locally, and the computed value is the answer.**

```console
$ python csv_agent.py data/sales.csv "which category had the highest sales in March"
Electronics
```

## Why

Generated code is only useful if you can tell when it is wrong, so the agent
ships with a regression suite that grades it.

## How it works

1. Describe the file: columns, types, date ranges, allowed text values.
2. Ask for code, not an answer. The model sees 3 sample rows, so the arithmetic
   happens in pandas.
3. Run it locally on a copy of the data.
4. On an error, send it back for repair, up to 3 attempts.

## Results

10 of 10 questions passed on both `claude-opus-5` and `claude-sonnet-5`
(2026-09-19). `python test_agent.py --self-check` recomputes every expected
answer from the CSV with no API calls.

## Run it

```bash
pip install -r requirements.txt
python csv_agent.py data/sales.csv "average revenue per order" --show-code
python test_agent.py
```

Two backends: `--backend api` (needs `ANTHROPIC_API_KEY`) or `--backend cli`
(the `claude` command line). Generated code runs through `exec` behind a regex
guard, which is not a sandbox: do not point it at untrusted input.

## Tools

Python, pandas, NumPy, Anthropic API. Sample data: 400 synthetic orders.
