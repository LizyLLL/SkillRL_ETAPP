from typing import List, Dict, Optional, Union
from datetime import datetime
import logging
import pandas as pd
from pandas import DataFrame
import requests
import os
import pickle
import json
from pyserini.search.lucene import LuceneSearcher

_logger = logging.getLogger(__name__)

# Module-level Wikipedia searcher singleton — shared across all Browser instances
# to avoid re-downloading / re-loading the 16.5 GB Lucene index on every call.
_wikipedia_searcher: Optional[LuceneSearcher] = None
_wikipedia_searcher_initialised: bool = False


def _get_wikipedia_searcher(local_index_path: Optional[str] = None) -> Optional[LuceneSearcher]:
    """Return a cached LuceneSearcher for Wikipedia.

    Resolution order:
      1. If ``local_index_path`` is provided and exists on disk, load from there.
      2. Else check the environment variable ``WIKIPEDIA_INDEX_PATH``.
      3. Fall back to ``from_prebuilt_index('wikipedia-kilt-doc')`` which
         downloads the index on first use.
    """
    global _wikipedia_searcher, _wikipedia_searcher_initialised

    if _wikipedia_searcher_initialised:
        return _wikipedia_searcher

    # Determine the index source:
    #   1. Explicit argument  2. Environment variable  3. Default local path
    default_local_path = "/data/oss_bucket_0/ETAPP/Lucene"
    index_path = local_index_path or os.environ.get("WIKIPEDIA_INDEX_PATH") or default_local_path

    if index_path and os.path.isdir(index_path):
        _logger.info("[Browser] Loading Wikipedia index from local path: %s", index_path)
        _wikipedia_searcher = LuceneSearcher(index_path)
    else:
        if index_path:
            _logger.warning(
                "[Browser] WIKIPEDIA_INDEX_PATH=%s does not exist, "
                "falling back to prebuilt index download.", index_path,
            )
        _logger.info("[Browser] Downloading prebuilt Wikipedia index (wikipedia-kilt-doc) ...")
        _wikipedia_searcher = LuceneSearcher.from_prebuilt_index('wikipedia-kilt-doc')

    _wikipedia_searcher_initialised = True
    return _wikipedia_searcher


class Browser:
    def __init__(self, name: str,
                 data_path: str = os.path.dirname(os.path.abspath(__file__)) + "/../../database/Web_Browsing/news_data.pkl",
                 wikipedia_index_path: Optional[str] = None,
                 ) -> None:
        """
        Initializes the web browser with history and bookmarks.

        Args:
            name: User name.
            data_path: Path to the news data pickle file.
            wikipedia_index_path: Optional local path to a pre-downloaded
                Wikipedia Lucene index directory.  If not provided, the
                environment variable ``WIKIPEDIA_INDEX_PATH`` is checked.
                If neither is set, the index will be downloaded on first
                ``search_from_wikipedia`` call (~16.5 GB).
        """
        self.name = name
        self._wikipedia_index_path = wikipedia_index_path

        self.app_id = None
        # Base URL for the WolframAlpha API
        self.url = "http://api.wolframalpha.com/v2/query"

        with open(data_path, 'rb') as file:
            self.news_data = pickle.load(file)

    def information_retrieval(self, query, topk, searcher):
        hits = searcher.search(query, topk)
        paragraphs = []
        titles = []
        for i in range(len(hits)):
            doc = searcher.doc(hits[i].docid)
            json_doc = json.loads(doc.raw())
            doc_text = json_doc['contents']
            title = doc_text.split('\n')[0]
            paragraphs.append(json_doc['contents'])
            titles.append(title)
        return paragraphs, titles

    def search_from_wikipedia(self, query: str, topk: int = 5) -> dict:
        """
        Searches Wikipedia for content based on a given query and returns the top k results.

        Args:
            query: The search term to look for on Wikipedia.
            topk: The number of top results to return. Defaults to 5.

        Returns:
            A dictionary containing the search status and the processed search results.
            The 'data' field contains a list of processed paragraphs, each in the
            format "title\ntruncated content".
        """
        searcher = _get_wikipedia_searcher(self._wikipedia_index_path)
        paragraphs, titles = self.information_retrieval(query, topk, searcher)
        processed_paragraphs = []
        for paragraph in paragraphs:
            lines = paragraph.split('\n')
            title = lines[0]
            content = ' '.join(lines[1:])
            truncated_content = ' '.join(content.split(' ')[:100])
            processed_paragraphs.append(title + '\n' + truncated_content)

        return {"status": "success", "data": processed_paragraphs}

    def search_news_by_category(self, category: str) -> dict:
        """
        Finds the news by category.

        Args:
            category: The category to search for news. should choose from
                [entertainment, world, business, sport, health, science, technology]

        Returns:
            A dictionary contains the search status and the search result
        """
        query = category
        for data in self.news_data:
            if data['category'] == query:
                return {"status": "success", "data": data}
        return {"status": "error", "message": f"The query {query} is not in defined category"}

    def search_heat_news(self) -> dict:
        """
        Fetches the latest hot news articles.

        Returns:
            A dictionary contains the search status and search result.
        """
        for data in self.news_data:
            if data['category'] == 'hot':
                return {"status": "success", "data": data['news']}


if __name__ == '__main__':
    # Example usage of the Browser class
    browser = Browser("John_Deo")
    print(browser.search_from_wikipedia("hhh"))
