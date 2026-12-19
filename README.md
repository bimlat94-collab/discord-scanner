ZLMA Trend Levels + Pivot Scanner → Discord

Scans tickers in tickers.txt on 15-minute bars during US market hours and posts alerts to Discord.

Alerts: ZLMA bullish/bearish cross, Trend Level ▲/▼ signals, each with the trend-level box, ATR, previous-day (or W/M) traditional pivots, nearest support/resistance, and a "pivot confluence" flag when a pivot sits near the signal.

Setup
Discord: Server Settings → Integrations → Webhooks → New Webhook → Copy URL.
Create a GitHub repo and push these files.
Repo → Settings → Secrets and variables → Actions → New secret DISCORD_WEBHOOK_URL = your webhook URL.
Repo → Settings → Actions → General → Workflow permissions → Read and write.
Actions tab → "Stock Scanner" → Run workflow to test.
Options (env vars in .github/workflows/scan.yml)
Var	Default	Meaning
INTERVAL	15m	Bar size (Yahoo limits 15m to ~60 days of history)
PIVOT_TF	D	Pivot period: D, W or M
LOOKBACK_BARS	2	Recent closed bars to check
ONLY_CONFLUENCE	false	Only alert when a pivot is near the signal
CONFLUENCE_ATR	0.5	"Near" = within this many ATRs
ZLMA_LENGTH	15	Same as the Pine input
TICKERS	–	Comma list overriding tickers.txt

Local test: pip install -r requirements.txt && TICKERS=AAPL,NVDA python scanner.py

Notes: data is from Yahoo Finance (free, can be delayed/occasionally flaky). Pine's ta.ema/atr seed slightly differently, so levels can differ by a few cents on short histories. Alerts are signals, not financial advice.
