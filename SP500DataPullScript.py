import os
import requests
import csv
import boto3
import time
from datetime import date, datetime
import pandas as pd
import finnhub

# Initialize AWS S3 client globally (reuse across invocations for efficiency)
s3_client = boto3.client('s3')
today = date.today()
today_str = today.strftime('%Y_%m_%d')
BUCKET_NAME = "the-data-space"
OBJECT_KEY = f"sp500_daily_data_{today_str}.csv"
csv_path = f"/tmp/{OBJECT_KEY}"

# Initialize Finnhub client
finnhub_client = finnhub.Client(api_key=os.environ.get("FINNHUB_API_KEY"))

def lambda_handler(event, context):
    if not os.environ.get("FINNHUB_API_KEY"):
        print("ERROR: Finnhub API key is not set in environment.")
        return {"statusCode": 500, "body": "API key missing"}

    # Step 1: Fetch the list of S&P 500 companies from Wikipedia
    wiki_url = 'https://en.wikipedia.org/wiki/List_of_S%26P_500_companies'
    tables = pd.read_html(wiki_url)
    sp500_table = tables[0]

    # Extract ticker symbols and company metadata
    sp500_tickers = sp500_table['Symbol'].tolist()
    company_names = dict(zip(sp500_table['Symbol'].str.replace('.', '-'), sp500_table['Security']))
    sectors = dict(zip(sp500_table['Symbol'].str.replace('.', '-'), sp500_table['GICS Sector']))
    industries = dict(zip(sp500_table['Symbol'].str.replace('.', '-'), sp500_table['GICS Sub-Industry']))

    # Fix tickers with dots (for API compatibility)
    sp500_tickers = [ticker.replace('.', '-') for ticker in sp500_tickers]

    records = []
    data_retrieval_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    for i, ticker in enumerate(sp500_tickers, 1):
        try:
            print(f"Fetching {ticker} ({i}/{len(sp500_tickers)})...")
            quote = finnhub_client.quote(ticker)
            profile = finnhub_client.company_profile2(symbol=ticker)

            if not quote or quote['o'] == 0:
                print(f"No data for {ticker}")
                continue

            open_price = quote['o']
            close_price = quote['c']
            high_price = quote['h']
            low_price = quote['l']
            prev_close = quote['pc']
            change = close_price - open_price
            percent_change = (change / open_price) * 100 if open_price else 0

            record = [
                ticker,
                profile.get('name', company_names.get(ticker, 'N/A')),
                profile.get('finnhubIndustry', sectors.get(ticker, 'N/A')),
                industries.get(ticker, 'N/A'),
                open_price,
                close_price,
                high_price,
                low_price,
                prev_close,
                change,
                percent_change,
                datetime.fromtimestamp(quote.get('t', time.time())).strftime('%Y-%m-%d %H:%M:%S'),
                datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                data_retrieval_time
            ]

            records.append(record)
            print(f"✓ Saved {ticker}")

            time.sleep(1)  # Respect Finnhub's 60/minute rate limit

        except Exception as e:
            print(f"Failed to fetch {ticker}: {e}")

    # Write records to CSV in /tmp
    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            "Ticker", "Company", "Sector", "Industry",
            "Open", "Price", "High", "Low", "PrevClose",
            "DailyChange", "PercentChange",
            "OpenTime", "CloseTime", "RetrievedAt"
        ])
        writer.writerows(records)

    # Upload CSV to S3
    try:
        s3_client.upload_file(csv_path, BUCKET_NAME, OBJECT_KEY)
        print(f"Uploaded {OBJECT_KEY} to s3://{BUCKET_NAME}/{OBJECT_KEY}")
    except Exception as e:
        print(f"ERROR: Failed to upload to S3: {e}")

    return {"statusCode": 200, "body": f"Processed {len(records)} symbols"}
