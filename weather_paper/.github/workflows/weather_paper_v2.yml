name: Weather Paper Trader V2 (APAC)

on:
  schedule:
    # 每天 01:30 UTC (北京时间 09:30)：自动结算前一日到期单 + 早盘建仓
    - cron: '30 1 * * *'
    # 每天 13:30 UTC (北京时间 21:30)：晚间补充扫描建仓
    - cron: '30 13 * * *'
  workflow_dispatch:

permissions:
  contents: write

jobs:
  run-paper-bot:
    runs-on: ubuntu-latest
    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Set up Python 3.11
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'

      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install requests numpy pandas

      - name: Run APAC Weather Paper V2
        run: |
          python weather_paper/weather_paper_gha_v2.py

      - name: Commit and push updated ledger
        run: |
          git config user.name "github-actions[bot]"
          git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
          git add weather_paper/data/
          if ! git diff --cached --quiet; then
            git commit -m "chore(weather-v2): update paper ledger & report [skip ci]"
            git push
          else
            echo "No ledger changes to commit."
          fi
