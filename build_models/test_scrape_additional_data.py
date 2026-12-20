import os
import unittest
from unittest.mock import patch

import httpx

from build_models import scrape_additional_data as scrape


def page(**body):
    return httpx.Response(200, json=body, request=httpx.Request("GET", "https://test.invalid"))


@patch.dict(os.environ, {"QUERY_TERM": "example", "API_KEY": "old",
                         "DATASET_X_PROVIDER": "blipbird", "BLIPBIRD_API_KEY": "new"}, clear=True)
@patch("time.sleep")
@patch.object(scrape.httpx, "get")
class SearchTest(unittest.TestCase):
    def test_two_pages_keep_cleaner_and_cap(self, get, sleep):
        post = {"author": {"userName": "demo"}, "text": "@hello https://example.com"}
        get.side_effect = [page(tweets=[post], has_next_page=True, next_cursor="a+/="),
                           page(tweets=[post, post], has_next_page=True)]
        with patch.object(scrape, "MAX_TWEETS", 2):
            self.assertEqual(scrape.fetch_tweets(), [{"user": "demo", "text": "hello"}] * 2)
        self.assertEqual(get.call_count, 2)
        self.assertEqual(get.call_args.args[0], "https://api.blipbird.com/twitter/tweet/advanced_search")
        self.assertEqual(get.call_args.kwargs["params"]["cursor"], "a+/=")
        self.assertEqual(get.call_args.kwargs["headers"], {"X-API-Key": "new"})
        self.assertFalse(get.call_args.kwargs["follow_redirects"])

    def test_terminal_errors_or_empty_data_do_not_write_csv(self, get, sleep):
        get.side_effect = [page(tweets=[], has_next_page=True, next_cursor="a"),
                           page(tweets=[], has_next_page=True, next_cursor="a"),
                           page(tweets=[]), httpx.Response(410, request=httpx.Request("GET", scrape.API_URL))]
        with patch.object(scrape.pd.DataFrame, "to_csv") as write:
            for error in (ValueError, SystemExit, httpx.HTTPStatusError):
                with self.assertRaises(error):
                    scrape.main()
            write.assert_not_called()

    def test_no_implicit_switch(self, get, sleep):
        with patch.dict(os.environ, BLIPBIRD_API_KEY=""), self.assertRaises(ValueError):
            scrape.fetch_tweets()
        get.assert_not_called()
        with patch.dict(os.environ, DATASET_X_PROVIDER=""):
            get.return_value = page(tweets=[])
            scrape.fetch_tweets()
        self.assertEqual(get.call_args.args[0], scrape.API_URL)
        self.assertEqual(get.call_args.kwargs["headers"], {"X-API-Key": "old"})
