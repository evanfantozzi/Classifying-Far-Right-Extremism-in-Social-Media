import httpx
import time
import pandas as pd 
import os 
from build_models.clean_and_shuffle_datasets import clean_text

# Global variables for scrape 
MAX_TWEETS = 250
API_URL = "https://api.twitterapi.io/twitter/tweet/advanced_search"

def fetch_tweets():
    """
    Collect up to MAX_TWEETS for QUERY_TERM. Set DATASET_X_PROVIDER=blipbird
    and BLIPBIRD_API_KEY to opt in. Pages are billed before the local cap.

    Returns:
        tweets: A list of cleaned tweet dictionaries 
    """
    
    blipbird = os.getenv("DATASET_X_PROVIDER") == "blipbird"
    key_name = "BLIPBIRD_API_KEY" if blipbird else "API_KEY"
    key = os.getenv(key_name, "").strip()
    query = os.getenv("QUERY_TERM", "").strip()
    if not key or not query:
        raise ValueError(f"Set {key_name} and QUERY_TERM before collecting data")
    url = "https://api.blipbird.com/twitter/tweet/advanced_search" if blipbird else API_URL
    seen = set()
    tweets = []
    cursor = ""

    while len(tweets) < MAX_TWEETS:
        params = {
            "query": query,
            "queryType": "Latest",
            "cursor": cursor
        }

        # Get data, add to tweets list 
        response = httpx.get(
            url, headers={"X-API-Key": key}, params=params, follow_redirects=False, timeout=30
        )
        response.raise_for_status()
        data = response.json()
        batch = data.get("tweets")
        if data.get("status") == "error" or not isinstance(batch, list):
            raise ValueError("Invalid search response")

        # For each tweet, extract user and clean text
        for tweet in batch:
            username = tweet.get("author", {}).get("userName", "")
            text = clean_text(tweet.get("text", ""))
            tweets.append({"user": username, "text": text})

        if len(tweets) >= MAX_TWEETS or not data.get("has_next_page"):
            break

        cursor = data.get("next_cursor")
        if not cursor or cursor in seen:
            raise ValueError("Missing or repeated search cursor")
        seen.add(cursor)
        time.sleep(3)

    return tweets[:MAX_TWEETS]

def main():
    filepath = "data/addional_data.csv"
    tweets = fetch_tweets()
    if not tweets:
        raise SystemExit("No tweets returned. Existing dataset left unchanged.")
    
    # Convert list of tweet dictionaries to csv file 
    pd.DataFrame(tweets).to_csv(filepath, index=False)


if __name__ == "__main__":
    main()
